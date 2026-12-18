"""Initialize from the selected offline actor and train on fresh synchronous CARLA episodes."""

import copy
import logging
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import torch

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, save
from rtra_vla.data.tokenization import REVISION
from rtra_vla.sft.config import Config
from rtra_vla.sft.experiment import archive, load_model
from rtra_vla.sft.model import DrivingModel
from rtra_vla.sft.training import restore
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.carla_world import CarlaWorld

from .config import Settings
from .online import Decision, episode, learn
from .training import checkpoint, configure, freeze_writeback, resume

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pilot:
    """One training group per start scene, with paired deterministic evaluation routes."""

    source: str
    sha256: str
    map_name: str
    dt: float
    timeout: float
    gamma: float
    trajectories: int
    horizon: int
    train_scenes: list[int]
    validation_scenes: list[int]

    @classmethod
    def load(cls, path: Path) -> "Pilot":
        """Reject invalid steps and scene leakage before starting the simulator."""
        with path.open("rb") as stream:
            cfg = cls(**tomllib.load(stream))
        if type(cfg.horizon) is not int or type(cfg.trajectories) is not int:
            raise ValueError("Horizon and trajectory count must be integers")
        if not (
            0 < cfg.dt <= 0.1
            and 0 < cfg.timeout < 300
            and 0 < cfg.gamma <= 1
            and cfg.trajectories >= 2
            and 1 <= cfg.horizon <= 30
        ):
            raise ValueError("Invalid timing, horizon or branch count")
        if (
            not cfg.train_scenes
            or not cfg.validation_scenes
            or any(
                type(i) != int or i < 0
                for i in cfg.train_scenes + cfg.validation_scenes
            )
        ):
            raise ValueError("Require nonempty nonnegative scene lists")
        if {i // 2 for i in cfg.train_scenes} & {i // 2 for i in cfg.validation_scenes}:
            raise ValueError("Validation routes must be held out")
        if len(set(cfg.validation_scenes)) != len(cfg.validation_scenes):
            raise ValueError("Repeated validation scene")
        return cfg


def _load_actor(
    root: Path, base: Path, sft: Config, prior: Settings, source: dict
) -> tuple[DrivingModel, Collator]:
    """Restore frozen writeback from 002, then exactly the trainable delta from 003-A."""
    sft_path = root / prior.sft_checkpoint
    if sha256(sft_path) != prior.sft_sha256:
        raise ValueError("SFT checkpoint digest mismatch")
    model, collate = load_model(base, sft)
    restore(sft_path, model, sft, source["provenance"]["split"])
    freeze_writeback(model)
    if source["weights"].keys() != {
        name for name, p in model.named_parameters() if p.requires_grad
    }:
        raise ValueError("Unexpected 003 parameter set")
    model.load_state_dict(source["weights"], strict=False)
    return model, collate


def _record(path: Path, steps: list[Decision], collate: Collator) -> dict:
    """Save ordered images, token IDs, submitted and confirmed controls for one episode."""
    path.mkdir(parents=True)
    rows = []
    for i, d in enumerate(steps):
        result = d.transition
        ids = d.window.decisions[-1].tolist()
        d.window.images[-1].save(path / f"{i:03d}.png")
        rows.append(
            {
                "step": i,
                "frame": result.observation.frame - 1,
                "next_frame": result.observation.frame,
                "ids": ids,
                "text": collate.processor.tokenizer.decode(ids),
                "speed_mps": d.window.speeds[-1],
                "command": d.command,
                "executed": result.executed,
                "reward": d.reward,
                "progress_m": result.progress_m,
                "offset_m": result.offset_m,
                "clearance_m": result.clearance_m,
                "collision": result.collision,
                "offroad": result.offroad,
                "next_speed_mps": result.observation.speed_mps,
            }
        )
    end = steps[-1].transition
    end.observation.image.save(path / "end.png")
    lines(path / "decisions.jsonl", rows)
    return {
        "scene": int(steps[0].window.clip),
        "steps": len(steps),
        "return": sum(s.reward for s in steps),
        "distance_m": sum(s.transition.progress_m for s in steps),
        "mean_offset_m": mean(s.transition.offset_m for s in steps),
        "collision": end.collision,
        "offroad": end.offroad,
        "initial_speed_mps": steps[0].window.speeds[0],
        "final_speed_mps": end.observation.speed_mps,
    }


def _evaluate(
    world: CarlaWorld,
    model: DrivingModel,
    collate: Collator,
    pilot: Pilot,
    frames: int,
    folder: Path,
) -> dict:
    """Greedy paired evaluation on routes disjoint from the online updates."""
    records = []
    for scene in pilot.validation_scenes:
        path = episode(world, model, collate, scene, frames, pilot.horizon, None)
        record = _record(folder / f"scene-{scene}", path, collate)
        logger.info("greedy %s %s", folder.name, record)
        records.append(record)
    return {
        "episodes": records,
        "mean_return": mean(r["return"] for r in records),
        "collisions": sum(r["collision"] for r in records),
        "departures": sum(r["offroad"] for r in records),
    }


def _probe(world: CarlaWorld, scene: int, folder: Path) -> dict:
    """Verify rendered observations, synchronized controls and distinct brake/throttle outcomes."""
    speeds = {}
    for label, cmd in [
        ("brake", (0.0, 0.0, 1.0, 0.0)),
        ("throttle", (0.0, 1.0, 0.0, 0.0)),
    ]:
        obs = world.reset(scene)
        obs.image.save(folder / f"{label}-start.png")
        for _ in range(5):
            result = world.step(cmd)
            if result.done:
                raise RuntimeError(f"Unexpected probe transition {result}")
        result.observation.image.save(folder / f"{label}-end.png")
        speeds[label] = [obs.speed_mps, result.observation.speed_mps]
        if obs.image.tobytes() == result.observation.image.tobytes():
            raise RuntimeError("Camera did not change during probe")
    if speeds["throttle"][1] <= speeds["brake"][1] + 0.5:
        raise RuntimeError(f"Brake and throttle probe failed {speeds}")
    world.reset(scene)
    for i in range(24):
        # Repeated constant controls would hide an occasional one-frame lag.
        varied = world.step((0.12 * (-1) ** i, (i % 5) / 5.0, 0.0, 0.0))
        if varied.done:
            raise RuntimeError(f"Unexpected end during changing-control probe at {i}")
    logger.info("probe speeds m/s %s", speeds)
    return speeds


def _train(
    world: CarlaWorld,
    model: DrivingModel,
    collate: Collator,
    pilot: Pilot,
    sft: Config,
    cfg: Settings,
    run: Path,
    provenance: dict,
    restart: Path | None,
) -> dict:
    """Freeze a copy of A, use fresh AdamW moments and save every complete group."""
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = configure(model, cfg)
    history = resume(restart, model, optimizer, provenance) if restart else []
    scores = run / "summary" / "metrics.json"
    artifacts = run / "artifacts"
    results = {"history": history}
    results["baseline"] = _evaluate(
        world, reference, collate, pilot, sft.frames, artifacts / "baseline"
    )
    save(scores, results)
    for index, scene in enumerate(pilot.train_scenes, 1):
        if index <= len(history):
            continue
        paths = []
        records = []
        for branch in range(pilot.trajectories):
            path = episode(world, model, collate, scene, sft.frames, pilot.horizon, cfg)
            record = _record(artifacts / f"group-{index}-path-{branch}", path, collate)
            logger.info("group=%d branch=%d %s", index, branch, record)
            paths.append(path)
            records.append(record)
        stats = learn(model, reference, optimizer, collate, paths, cfg, sft.clip_norm)
        if index == 1:
            first = stats["epochs"][0]
            if (
                min(first["head_grad"], first["lora_grad"]) <= 0
                or max(
                    abs(first[k])
                    for k in (
                        "text_kl",
                        "action_kl",
                        "text_ratio_abs_error",
                        "action_ratio_abs_error",
                    )
                )
                > 1e-5
            ):
                raise RuntimeError(f"Initial update failed {first}")
        if stats["text_logp_cache_mae"] > 0.25 or stats["action_logp_cache_mae"] > 1:
            raise RuntimeError(f"Replay mismatch {stats}")
        logger.info("group=%d optimization=%s", index, stats)
        history.append({"group": index, "paths": records, "train": stats})
        checkpoint(
            run / "checkpoints" / f"group-{index}.pt",
            model,
            optimizer,
            provenance,
            history,
        )
        save(scores, results)
    results["trained"] = _evaluate(
        world, model, collate, pilot, sft.frames, artifacts / "trained"
    )
    results["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save(scores, results)
    return results


def run_carla(
    root: Path, run_id: str, pilot: Pilot, port: int, mode: str, restart: Path | None
) -> None:
    """Verify checkpoint lineage, run the selected CARLA stage and finalize the ledger."""
    run = root / "runs" / "004-closed-loop" / Layout(root, run_id).version
    base = root / "models" / REVISION
    source_path = root / pilot.source
    if sha256(source_path) != pilot.sha256:
        raise ValueError(f"A checkpoint digest mismatch: {source_path}")
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    origin = source["provenance"]
    sft = Config(**origin["settings"]["sft"])
    prior = Settings(**origin["settings"]["rl"])
    if (
        origin["revision"] != REVISION
        or prior.gamma != 0
        or source["history"][-1]["batch"] != 100
    ):
        raise ValueError("Expected 003-A batch 100")
    if mode == "smoke":
        pilot = replace(
            pilot,
            horizon=4,
            trajectories=2,
            train_scenes=pilot.train_scenes[:1],
            validation_scenes=pilot.validation_scenes[:1],
        )
    cfg = replace(prior, gamma=pilot.gamma, trajectories=pilot.trajectories)
    settings = {
        "pilot": asdict(pilot),
        "source_settings": origin["settings"],
        "port": port,
    }
    torch.manual_seed(sft.seed)
    with (
        archive(
            run,
            sft,
            settings,
            base,
            mode,
            restart or source_path,
            {"initial_actor": str(source_path), "datasets": []},
        ) as ledger,
        CarlaWorld(port, pilot.dt, (sft.width, sft.height), pilot.timeout) as world,
    ):
        if world.map_name.split("/")[-1] != pilot.map_name or max(
            pilot.train_scenes + pilot.validation_scenes
        ) // 2 >= len(world.routes):
            raise ValueError(
                f"Map {world.map_name} has {len(world.routes)} suitable routes"
            )
        provenance = {
            "map": world.map_name,
            "carla": world.version,
            "pilot": asdict(pilot),
            "revision": REVISION,
        }
        save(run / "summary" / "environment.json", provenance)
        if mode == "probe":
            speeds = _probe(world, pilot.train_scenes[0], run / "artifacts")
            save(run / "summary" / "metrics.json", {"speeds_mps": speeds})
            ledger["report"] = (
                f"# {run_id}\n\nCARLA camera and controls verified. Speeds in m/s {speeds}.\n"
            )
            return
        model, collate = _load_actor(root, base, sft, prior, source)
        del source
        result = _train(
            world, model, collate, pilot, sft, cfg, run, provenance, restart
        )
        a, b = result["baseline"], result["trained"]
        ledger["report"] = (
            f"# {run_id}\n\n{world.map_name}, {len(b['episodes'])} held-out episodes. "
            f"Mean return {a['mean_return']:.4f} to {b['mean_return']:.4f}. "
            f"Collisions {a['collisions']} to {b['collisions']}. "
            f"Departures {a['departures']} to {b['departures']}. "
            "Short synchronous episodes with isolated lanes and stationary obstacles.\n"
        )
