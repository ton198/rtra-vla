"""Own actors and synchronize one dedicated CARLA server. Rewards and policy live outside."""

import math
from contextlib import ExitStack
from queue import Empty, Queue
from threading import Event
from types import TracebackType
from typing import Self

import carla
import numpy as np
from PIL import Image

from rtra_vla.data.schema import Action

from .interface import Observation, Transition


def _image(queue: Queue, frame: int, timeout: float) -> Image.Image:
    """Match an RGB measurement to the just-completed tick, ignoring warmup frames."""
    while True:
        try:
            image = queue.get(timeout=timeout)
        except Empty as error:
            raise TimeoutError(f"No CARLA RGB for frame {frame}") from error
        if image.frame >= frame:
            break
    if image.frame != frame:
        raise RuntimeError(f"Camera skipped world frame {frame}, got {image.frame}")
    rgb = Image.frombytes(
        "RGB", (image.width, image.height), image.raw_data, "raw", "BGRX"
    )
    if np.asarray(rgb).std() < 1:
        raise RuntimeError(f"Blank CARLA camera at frame {frame}")
    return rgb


def _route(road: carla.Map, spawn: carla.Transform) -> list[carla.Waypoint]:
    """Select an unambiguous forward lane for a short isolated driving episode."""
    wp = road.get_waypoint(spawn.location)
    route = [wp]
    for _ in range(40):
        ahead = route[-1].next(1.0)
        if len(ahead) != 1 or ahead[0].is_junction or ahead[0].lane_width < 3:
            return []
        route.append(ahead[0])
    return [] if wp.is_junction else route


def _projection(location: carla.Location, path: np.ndarray) -> tuple[float, float]:
    """Project XY onto the nearest polyline segment, returning progress and distance in m."""
    segments = np.diff(path, axis=0)
    rel = np.array([location.x, location.y]) - path[:-1]
    fraction = ((rel * segments).sum(1) / (segments**2).sum(1)).clip(0, 1)
    dist = np.linalg.norm(rel - fraction[:, None] * segments, axis=1)
    index = dist.argmin()
    return float(index + fraction[index]), float(dist[index])


class CarlaWorld:
    """One local synchronous world. Never attach to a running shared driving simulation."""

    def __init__(
        self,
        port: int,
        dt: float,
        size: tuple[int, int] | None,
        timeout: float,
        *,
        vehicle: str = "vehicle.tesla.model3",
    ) -> None:
        """Enumerate stable spawns. Pass size=None for state-only physics without RGB."""
        self.client = carla.Client("127.0.0.1", port)
        self.client.set_timeout(timeout)
        self.timeout = timeout
        self.version = self.client.get_server_version()
        if self.version != self.client.get_client_version():
            raise ValueError(
                f"CARLA version mismatch: {self.version} vs {self.client.get_client_version()}"
            )
        self.world = self.client.get_world()
        road = self.world.get_map()
        self.map_name = road.name
        spawns = sorted(
            road.get_spawn_points(),
            key=lambda s: (s.location.x, s.location.y, s.rotation.yaw),
        )
        self.routes = [r for s in spawns if (r := _route(road, s))]
        if not self.routes:
            raise RuntimeError(f"No usable routes on {road.name}")
        self.dt = dt
        self.size = size
        self.vehicle = vehicle
        self.launch_mps = 6.0
        self.lead_m = 13
        self.actors = ExitStack()
        self.ready = False

    def __enter__(self) -> Self:
        """Switch to synchronous ticks only in an empty world."""
        if self.world.get_actors().filter("vehicle.*"):
            raise RuntimeError("Expected a dedicated empty CARLA world")
        self.original = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.no_rendering_mode = self.size is None
        settings.fixed_delta_seconds = self.dt
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = math.ceil(self.dt / 0.01)
        self.world.apply_settings(settings)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Release sensors before their vehicle and restore prior tick settings even on errors."""
        try:
            self.actors.close()
        finally:
            self.world.apply_settings(self.original)
            self.ready = False

    def _car(
        self, waypoint: carla.Waypoint, lateral_m: float = 0, yaw_deg: float = 0
    ) -> carla.Vehicle:
        """Place a deterministic vehicle slightly above the road surface."""
        pose = waypoint.transform
        right = pose.get_right_vector()
        pose.location.x += lateral_m * right.x
        pose.location.y += lateral_m * right.y
        pose.location.z += 0.35
        pose.rotation.yaw += yaw_deg
        bp = self.world.get_blueprint_library().find(self.vehicle)
        vehicle = self.world.spawn_actor(bp, pose)
        self.actors.callback(vehicle.destroy)
        return vehicle

    def _submit(
        self,
        vehicle: carla.Vehicle,
        control: carla.VehicleControl,
        velocity: carla.Vector3D | None = None,
    ) -> None:
        """Wait for RPC acknowledgement before advancing the world exactly once elsewhere."""
        commands = [carla.command.ApplyVehicleControl(vehicle.id, control)]
        if velocity is not None:
            commands.append(carla.command.ApplyTargetVelocity(vehicle.id, velocity))
        responses = self.client.apply_batch_sync(commands, False)
        for response in responses:
            if response.has_error():
                raise RuntimeError(
                    f"CARLA rejected control for {vehicle.id}: {response.error}"
                )

    def straight_roads(self, scenes: list[int]) -> list[int]:
        """Return OpenDRIVE road IDs only for straight routes contained on one road."""
        roads = []
        for scene in scenes:
            route = self.routes[scene // 2]
            first = route[0]
            yaw = first.transform.rotation.yaw
            if any(
                p.road_id != first.road_id
                or abs((p.transform.rotation.yaw - yaw + 180) % 360 - 180) > 1
                for p in route
            ):
                raise ValueError(f"Scene {scene} is not a single straight road")
            roads.append(first.road_id)
        return roads

    def reset(
        self, seed: int, *, lateral_m: float = 0, yaw_deg: float = 0
    ) -> Observation:
        """Offset ego from route seed//2 and create a parked lead for odd seeds only."""
        self.ready = False
        self.actors.close()
        self.world.tick(self.timeout)
        route = self.routes[seed // 2]
        self.path = np.array(
            [[p.transform.location.x, p.transform.location.y] for p in route]
        )
        self.lane_width = min(p.lane_width for p in route)
        self.ego = self._car(route[0], lateral_m, yaw_deg)
        self.lead = self._car(route[self.lead_m]) if seed % 2 else None
        if self.lead:
            self._submit(self.lead, carla.VehicleControl(hand_brake=True))
        bps = self.world.get_blueprint_library()
        if self.size is not None:
            self._attach_camera(bps)
        contact = self.world.spawn_actor(
            bps.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego
        )
        self.actors.callback(contact.destroy)
        collided = Event()
        self.collided = collided

        def mark_collision(event: carla.CollisionEvent) -> None:
            """Latch any contact for this episode, including during camera readout."""
            collided.set()

        contact.listen(mark_collision)
        self.actors.callback(contact.stop)
        self._submit(self.ego, carla.VehicleControl(brake=1.0))
        for _ in range(12):
            self.world.tick(self.timeout)
        self._submit(
            self.ego,
            carla.VehicleControl(),
            self.ego.get_transform().get_forward_vector() * self.launch_mps,
        )
        obs = self._advance()
        self.progress, _ = _projection(self.ego.get_location(), self.path)
        if self.collided.is_set():
            raise RuntimeError(f"Collision during reset for scene {seed}")
        self.ready = True
        return obs

    def _attach_camera(self, bps: carla.BlueprintLibrary) -> None:
        """Bind the optional RGB stream to this episode's sensor queue."""
        camera = bps.find("sensor.camera.rgb")
        for key, value in zip(
            ("image_size_x", "image_size_y", "fov"), (*self.size, 90), strict=True
        ):
            camera.set_attribute(key, str(value))
        mount = carla.Transform(carla.Location(x=0.8, z=1.65))
        sensor = self.world.spawn_actor(camera, mount, attach_to=self.ego)
        self.actors.callback(sensor.destroy)
        self.images = Queue()
        sensor.listen(self.images.put)
        self.actors.callback(sensor.stop)

    def drive_lead(self, throttle: float, brake: float) -> None:
        """Release the parked lead and submit its next command before the ego tick."""
        if self.lead is None or not self.ready:
            raise RuntimeError("A live lead vehicle is required")
        self._submit(self.lead, carla.VehicleControl(throttle=throttle, brake=brake))

    def clearance(self) -> float | None:
        """Estimate bumper clearance in metres for two aligned vehicles."""
        if self.lead is None:
            return None
        return (
            self.ego.get_location().distance(self.lead.get_location())
            - self.ego.bounding_box.extent.x
            - self.lead.bounding_box.extent.x
        )

    def _advance(self) -> Observation:
        """Read any requested camera and signed velocity from the same simulation frame."""
        self.frame = self.world.tick(self.timeout)
        image = (
            _image(self.images, self.frame, self.timeout)
            if self.size is not None
            else None
        )
        speed = self.ego.get_velocity().dot(
            self.ego.get_transform().get_forward_vector()
        )
        if self.world.get_snapshot().frame != self.frame:
            raise RuntimeError("Another client advanced CARLA")
        return Observation(image, speed, self.frame)

    def step(self, command: Action) -> Transition:
        """Submit one action, tick once and measure actual controls and route-relative movement."""
        if not self.ready:
            raise RuntimeError("Reset required before step")
        steer, throttle, brake, reverse = command
        if not (
            -1 <= steer <= 1
            and 0 <= throttle <= 1
            and 0 <= brake <= 1
            and reverse in (0, 1)
        ):
            raise ValueError(f"Invalid control {command}")
        self.ready = False
        self._submit(
            self.ego,
            carla.VehicleControl(
                steer=steer, throttle=throttle, brake=brake, reverse=bool(reverse)
            ),
        )
        frame = self.frame
        obs = self._advance()
        if self.frame != frame + 1:
            raise RuntimeError(
                f"Expected next frame after {frame}, received {self.frame}"
            )
        control = self.ego.get_control()
        executed = (
            control.steer,
            control.throttle,
            control.brake,
            float(control.reverse),
        )
        if any(abs(a - b) > 0.002 for a, b in zip(command, executed, strict=True)):
            raise RuntimeError(
                f"Unexpected control at frame {self.frame}: {command} vs {executed}"
            )
        along, offset = _projection(self.ego.get_location(), self.path)
        result = Transition(
            obs,
            executed,
            along - self.progress,
            offset,
            self.collided.is_set(),
            offset > self.lane_width / 2,
            self.clearance(),
        )
        self.progress = along
        self.ready = not result.done
        return result
