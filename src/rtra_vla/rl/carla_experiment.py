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
from .curriculum import Course, Lesson
from .online import Decision, driving_reward, episode, learn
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
    train_scenes: list[int]
    validation_scenes: list[int]
    horizon: int | None = None
    course: Course | None = None
    sigma: list[float] | None = None

    @classmethod
    def load(cls, path: Path) -> "Pilot":
        """Reject invalid steps and scene leakage before starting the simulator."""
        with path.open("rb") as stream:
            fields = tomllib.load(stream)
        if "course" in fields:
            course = fields.pop("course")
            lessons = [Lesson(**item) for item in course.pop("lessons")]
            fields["course"] = Course(lessons=lessons, **course)
        cfg = cls(**fields)
        if (cfg.course is None) == (cfg.horizon is None):
            raise ValueError("Specify either horizon or course")
        if cfg.horizon is not None and (
            type(cfg.horizon) is not int or not 1 <= cfg.horizon <= 30
        ):
            raise ValueError("Invalid horizon")
        if type(cfg.trajectories) is not int:
            raise ValueError("Horizon and trajectory count must be integers")
        if not (
            0 < cfg.dt <= 0.1
            and 0 < cfg.timeout < 300
            and 0 < cfg.gamma <= 1
            and cfg.trajectories >= 2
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
        if cfg.course:
            if any(i % 2 for i in cfg.train_scenes + cfg.validation_scenes):
                raise ValueError("Use even empty-lane scene IDs for the course")
            if cfg.course.min_passes > len(cfg.validation_scenes):
                raise ValueError("Pass count exceeds validation set")
        return cfg

    def settings(self) -> dict:
        """Preserve the original single-stage provenance for earlier checkpoints."""
        return {key: value for key, value in asdict(self).items() if value is not None}

    def policy_settings(self, prior: Settings) -> Settings:
        """Set the same action scales for collection, likelihood replay and reference KL."""
        return replace(
            prior,
            gamma=self.gamma,
            trajectories=self.trajectories,
            sigma=prior.sigma if self.sigma is None else self.sigma,
        )

    def smoke(self) -> "Pilot":
        """Exercise only one short group without qualifying for a later lesson."""
        changes = {
            "trajectories": 2,
            "train_scenes": self.train_scenes[:1],
            "validation_scenes": self.validation_scenes[:1],
        }
        if self.course:
            short = replace(self.course.lessons[0], horizon=5)
            return replace(
                self,
                course=replace(self.course, lessons=[short], min_passes=1),
                **changes,
            )
        return replace(self, horizon=4, **changes)


@dataclass(frozen=True)
class ActorSource:
    """A verified 003-A update and the exact SFT configuration needed to restore it."""

    sft: Config
    prior: Settings
    source: dict

    @classmethod
    def read(cls, root: Path, pilot: Pilot) -> "ActorSource":
        """Check the run lineage and load only numeric checkpoint data on the CPU."""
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
        return cls(sft, prior, source)

    def build(self, root: Path) -> tuple[DrivingModel, Collator]:
        """Restore the SFT writeback and apply exactly the trainable 003-A delta."""
        sft_path = root / self.prior.sft_checkpoint
        if sha256(sft_path) != self.prior.sft_sha256:
            raise ValueError("SFT checkpoint digest mismatch")
        model, collate = load_model(root / "models" / REVISION, self.sft)
        restore(sft_path, model, self.sft, self.source["provenance"]["split"])
        freeze_writeback(model)
        if self.source["weights"].keys() != {
            name for name, p in model.named_parameters() if p.requires_grad
        }:
            raise ValueError("Unexpected 003 parameter set")
        model.load_state_dict(self.source["weights"], strict=False)
        return model, collate


def _record(
    path: Path,
    steps: list[Decision],
    collate: Collator,
    course: Course | None,
    lesson: Lesson | None,
) -> dict:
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
    record = {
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
    if course and lesson:
        transitions = [d.transition for d in steps]
        record["success"] = course.success(lesson, transitions)
        record["peak_speed_mps"] = max(
            abs(t.observation.speed_mps) for t in transitions
        )
        record["final_clearance_m"] = end.clearance_m
    return record


def _drive(
    world: CarlaWorld,
    model: DrivingModel,
    collate: Collator,
    pilot: Pilot,
    lesson: Lesson | None,
    frames: int,
    scene: int,
    cfg: Settings | None,
    folder: Path,
) -> tuple[list[Decision], dict]:
    """Use the same scene, reward and reporting rules for sampling and validation."""
    if lesson and lesson.lead_m is not None:
        scene += 1
    path = episode(
        world,
        model,
        collate,
        scene,
        frames,
        lesson.horizon if lesson else pilot.horizon,
        cfg,
        pilot.course.reward if pilot.course else driving_reward,
    )
    return path, _record(folder, path, collate, pilot.course, lesson)


def _evaluate(
    world: CarlaWorld,
    model: DrivingModel,
    collate: Collator,
    pilot: Pilot,
    frames: int,
    folder: Path,
    lesson: Lesson | None,
) -> dict:
    """Greedy paired evaluation on routes disjoint from the online updates."""
    records = []
    for scene in pilot.validation_scenes:
        _, record = _drive(
            world,
            model,
            collate,
            pilot,
            lesson,
            frames,
            scene,
            None,
            folder / f"scene-{scene}",
        )
        logger.info("greedy %s %s", folder.name, record)
        records.append(record)
    metrics = {
        "episodes": records,
        "mean_return": mean(r["return"] for r in records),
        "collisions": sum(r["collision"] for r in records),
        "departures": sum(r["offroad"] for r in records),
    }
    if pilot.course:
        metrics["successes"] = sum(r["success"] for r in records)
        metrics["passed"] = pilot.course.passed(
            metrics["successes"], metrics["collisions"], metrics["departures"]
        )
    return metrics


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


def _group(
    world: CarlaWorld,
    model: DrivingModel,
    reference: DrivingModel,
    optimizer: torch.optim.AdamW,
    collate: Collator,
    pilot: Pilot,
    sft: Config,
    cfg: Settings,
    artifacts: Path,
    lesson: Lesson | None,
    index: int,
    scene: int,
) -> dict:
    """Execute and replay matched siblings, rejecting unstable updates before saving."""
    paths = []
    records = []
    for branch in range(pilot.trajectories):
        path, record = _drive(
            world,
            model,
            collate,
            pilot,
            lesson,
            sft.frames,
            scene,
            cfg,
            artifacts / f"group-{index}-path-{branch}",
        )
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
    return {"group": index, "paths": records, "train": stats}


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
    if pilot.course:
        results["stages"] = []
    for stage, lesson in enumerate(pilot.course.lessons if pilot.course else [None]):
        start = stage * len(pilot.train_scenes)
        last = start + len(pilot.train_scenes)
        if len(history) > last:
            results["stages"].append(history[last - 1]["assessment"])
            continue
        folder = artifacts / f"stage-{stage + 1}" if lesson else artifacts
        if lesson and lesson.lead_m is not None:
            world.lead_m = lesson.lead_m
        metrics = {
            "baseline": _evaluate(
                world,
                reference,
                collate,
                pilot,
                sft.frames,
                folder / "baseline",
                lesson,
            )
        }
        if lesson:
            results["stages"].append(metrics)
        else:
            results.update(metrics)
        save(scores, results)
        for index, scene in enumerate(pilot.train_scenes, start + 1):
            if index <= len(history):
                continue
            history.append(
                _group(
                    world,
                    model,
                    reference,
                    optimizer,
                    collate,
                    pilot,
                    sft,
                    cfg,
                    folder,
                    lesson,
                    index,
                    scene,
                )
            )
            checkpoint(
                run / "checkpoints" / f"group-{index}.pt",
                model,
                optimizer,
                provenance,
                history,
            )
            save(scores, results)
        metrics["trained"] = _evaluate(
            world, model, collate, pilot, sft.frames, folder / "trained", lesson
        )
        if not lesson:
            results.update(metrics)
            break
        history[-1]["assessment"] = metrics
        logger.info(
            "stage=%d successes=%d passed=%s",
            stage + 1,
            metrics["trained"]["successes"],
            metrics["trained"]["passed"],
        )
        save(scores, results)
        if not metrics["trained"]["passed"]:
            break
    results["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save(scores, results)
    return results


def run_carla(
    root: Path,
    run_id: str,
    pilot: Pilot,
    port: int,
    mode: str,
    restart: Path | None,
    *,
    topic: str,
) -> None:
    """Verify checkpoint lineage, run the selected CARLA stage and finalize the ledger."""
    run = root / "runs" / Layout(root, topic).version / Layout(root, run_id).version
    base = root / "models" / REVISION
    source_path = root / pilot.source
    start = ActorSource.read(root, pilot)
    prior, sft = start.prior, start.sft
    if mode == "smoke":
        pilot = pilot.smoke()
    cfg = pilot.policy_settings(prior)
    settings = {
        "pilot": pilot.settings(),
        "source_settings": start.source["provenance"]["settings"],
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
            "pilot": pilot.settings(),
            "revision": REVISION,
        }
        if pilot.course:
            world.launch_mps = pilot.course.launch_mps
            train = world.straight_roads(pilot.train_scenes)
            validation = world.straight_roads(pilot.validation_scenes)
            if set(train) & set(validation) or len(set(validation)) != len(validation):
                raise ValueError("Require distinct held-out roads")
            provenance["roads"] = {"train": train, "validation": validation}
        save(run / "summary" / "environment.json", provenance)
        if mode == "probe":
            speeds = _probe(world, pilot.train_scenes[0], run / "artifacts")
            save(run / "summary" / "metrics.json", {"speeds_mps": speeds})
            ledger["report"] = (
                f"# {run_id}\n\nCARLA camera and controls verified. Speeds in m/s {speeds}.\n"
            )
            return
        model, collate = start.build(root)
        del start
        result = _train(
            world, model, collate, pilot, sft, cfg, run, provenance, restart
        )
        if pilot.course:
            lines_out = [
                f"# {run_id}",
                "",
                "Paired greedy CARLA episodes against the frozen actor.",
            ]
            for i, metrics in enumerate(result["stages"], 1):
                a, b = metrics["baseline"], metrics["trained"]
                lines_out.append(
                    f"Stage {i} on {len(b['episodes'])} roads. Successes {a['successes']} to {b['successes']}. "
                    f"Mean return {a['mean_return']:.4f} to {b['mean_return']:.4f}. "
                    f"Collisions {b['collisions']}, departures {b['departures']}, passed {b['passed']}."
                )
            ledger["report"] = "\n\n".join(lines_out) + "\n"
            return
        a, b = result["baseline"], result["trained"]
        ledger["report"] = (
            f"# {run_id}\n\n{world.map_name}, {len(b['episodes'])} held-out episodes. "
            f"Mean return {a['mean_return']:.4f} to {b['mean_return']:.4f}. "
            f"Collisions {a['collisions']} to {b['collisions']}. "
            f"Departures {a['departures']} to {b['departures']}. "
            "Short synchronous episodes with isolated lanes and stationary obstacles.\n"
        )
