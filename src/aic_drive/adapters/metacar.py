from __future__ import annotations

from collections.abc import Callable, Iterator
from math import cos, radians, sin
from typing import Any

from aic_drive.domain import (
    ControlCommand,
    EgoState,
    Observation,
    ObstacleObservation,
    Pose2D,
    StepResult,
    TrafficLightObservation,
    Vec2,
)

_GEAR_ATTRIBUTES = {
    "N": "NEUTRAL",
    "D": "DRIVE",
    "R": "REVERSE",
    "P": "PARKING",
}

_OBSTACLE_KIND_BY_VALUE = {
    4: "PEDESTRIAN",
    6: "CAR",
    7: "STATIC",
    8: "BICYCLE",
    12: "ROAD_MARK",
    13: "TRAFFIC_SIGN",
    15: "TRAFFIC_LIGHT",
    17: "RIDER",
    18: "TRUCK",
    19: "BUS",
    20: "SPECIAL_VEHICLE",
    21: "MOTORCYCLE",
    22: "DYNAMIC",
    26: "SPEED_LIMIT_SIGN",
    27: "BICYCLE_STATIC",
    29: "ROAD_OBSTACLE",
    30: "PARKING_SLOT",
}

_NON_COLLISION_OBSTACLE_KINDS = {
    "PARKING_SLOT",
    "ROAD_MARK",
    "SPEED_LIMIT_SIGN",
    "TRAFFIC_LIGHT",
    "TRAFFIC_SIGN",
}


def _build_vehicle_control(command: ControlCommand) -> Any:
    try:
        from metacar import GearMode, VehicleControl
    except ImportError as exc:
        raise RuntimeError(
            "MetaCar is not installed in this Python environment. "
            "Install the SDK from algorithm/requirements.txt first."
        ) from exc

    gear_name = _GEAR_ATTRIBUTES[command.gear]
    gear = getattr(GearMode, gear_name)
    emergency_stop = command.emergency_stop or command.gear == "P"
    return VehicleControl(
        throttle=0.0 if emergency_stop else command.throttle,
        brake=1.0 if emergency_stop else command.brake,
        # Official MetaCar uses +1 for right; internal control uses +1 for left.
        steering=-command.steering,
        gear=gear,
        left_blinker_on=command.left_blinker_on,
        right_blinker_on=command.right_blinker_on,
        hazard_lights_on=command.hazard_lights_on,
        headlights_on=command.headlights_on,
    )


def _route_points(sim_car_msg: Any, static_data: Any) -> tuple[Vec2, ...]:
    route = getattr(static_data, "route", ())
    trajectory = getattr(sim_car_msg, "trajectory", None)
    points = route or trajectory or ()
    return tuple(Vec2(float(point.x), float(point.y)) for point in points)


def _target_point(sim_car_msg: Any, static_data: Any) -> Vec2 | None:
    scene_status = sim_car_msg.scene_status
    candidates = [getattr(scene_status, "end_point", None)]
    scene_name = str(scene_status.sub_scene_name)
    for sub_scene in getattr(static_data, "sub_scenes", ()):
        if str(getattr(sub_scene, "name", "")) == scene_name:
            candidates.append(getattr(sub_scene, "end_point", None))
            break

    for point in candidates:
        if point is not None:
            return Vec2(float(point.x), float(point.y))
    return None


def _obstacle_kind(obstacle: Any) -> str:
    obstacle_type = getattr(obstacle, "type", None)
    enum_name = getattr(obstacle_type, "name", None)
    if enum_name is not None:
        return str(enum_name).upper()
    try:
        return _OBSTACLE_KIND_BY_VALUE.get(
            int(obstacle_type),
            "UNKNOWN",
        )
    except (TypeError, ValueError):
        return "UNKNOWN"


def _forward_obstacle_distances(
    sim_car_msg: Any,
) -> tuple[float | None, float | None, float | None]:
    pose = sim_car_msg.pose_gnss
    heading = -radians(float(pose.ori_z))
    cos_heading = cos(heading)
    sin_heading = sin(heading)
    ego_length = float(getattr(sim_car_msg.main_vehicle, "length", 0.0))
    scene_name = str(sim_car_msg.scene_status.sub_scene_name)
    forward_corridor = 10.0 if "超车" in scene_name else 2.5
    candidates: list[tuple[float, float, float]] = []

    for obstacle in getattr(sim_car_msg, "obstacles", ()):
        if _obstacle_kind(obstacle) in _NON_COLLISION_OBSTACLE_KINDS:
            continue
        dx = float(obstacle.pos_x) - float(pose.pos_x)
        dy = float(obstacle.pos_y) - float(pose.pos_y)
        longitudinal = cos_heading * dx + sin_heading * dy
        lateral = -sin_heading * dx + cos_heading * dy

        # Ignore objects behind or outside a conservative driving corridor.
        if longitudinal <= 0.0 or abs(lateral) > forward_corridor:
            continue

        obstacle_length = float(getattr(obstacle, "length", 0.0))
        clearance = longitudinal - (ego_length + obstacle_length) / 2.0
        candidates.append((max(0.0, clearance), longitudinal, lateral))

    if not candidates:
        return None, None, None
    nearest_clearance = min(candidate[0] for candidate in candidates)
    forward = min(candidates, key=lambda candidate: candidate[1])
    return nearest_clearance, forward[1], forward[2]


def _obstacles(sim_car_msg: Any) -> tuple[ObstacleObservation, ...]:
    obstacles: list[ObstacleObservation] = []
    for obstacle in getattr(sim_car_msg, "obstacles", ()):
        obstacles.append(
            ObstacleObservation(
                id=int(getattr(obstacle, "id", -1)),
                kind=_obstacle_kind(obstacle),
                position=Vec2(
                    float(obstacle.pos_x),
                    float(obstacle.pos_y),
                ),
                heading_rad=-radians(float(getattr(obstacle, "ori_z", 0.0))),
                length_m=float(getattr(obstacle, "length", 0.0)),
                width_m=float(getattr(obstacle, "width", 0.0)),
                velocity_mps=Vec2(
                    float(getattr(obstacle, "vel_x", 0.0)),
                    float(getattr(obstacle, "vel_y", 0.0)),
                ),
                extra_info=str(getattr(obstacle, "extra_info", "") or ""),
            )
        )
    return tuple(obstacles)


def _traffic_lights(
    sim_car_msg: Any,
    stop_lines_by_road: dict[str, Vec2],
) -> tuple[TrafficLightObservation, ...]:
    traffic_lights: list[TrafficLightObservation] = []
    for group in getattr(sim_car_msg, "traffic_light_groups", ()):
        for light in getattr(group, "traffic_lights", ()):
            position = getattr(light, "position")
            road_id = str(getattr(light, "road_id", ""))
            traffic_lights.append(
                TrafficLightObservation(
                    road_id=road_id,
                    position=Vec2(
                        float(position.x),
                        float(position.y),
                    ),
                    straight_state=str(
                        getattr(light.straight_state, "name", light.straight_state)
                    ),
                    left_state=str(
                        getattr(light.left_state, "name", light.left_state)
                    ),
                    right_state=str(
                        getattr(light.right_state, "name", light.right_state)
                    ),
                    straight_remaining_s=float(
                        getattr(light, "straight_remaining_time", 0.0)
                    ),
                    left_remaining_s=float(
                        getattr(light, "left_remaining_time", 0.0)
                    ),
                    right_remaining_s=float(
                        getattr(light, "right_remaining_time", 0.0)
                    ),
                    stop_line=stop_lines_by_road.get(road_id),
                )
            )
    return tuple(traffic_lights)


def _stop_sign_lines(static_data: Any) -> tuple[Vec2, ...]:
    stop_lines: list[Vec2] = []
    for road in getattr(static_data, "roads", ()):
        sign_type = getattr(road, "traffic_sign_type", None)
        sign_name = str(getattr(sign_type, "name", sign_type))
        if sign_name not in {"STOP_SIGN", "2"}:
            continue
        for point in getattr(road, "stop_line", ()):
            stop_lines.append(Vec2(float(point.x), float(point.y)))
    return tuple(stop_lines)


def _traffic_light_stop_lines(static_data: Any) -> dict[str, Vec2]:
    stop_lines: dict[str, Vec2] = {}
    for road in getattr(static_data, "roads", ()):
        points = tuple(getattr(road, "stop_line", ()))
        if not points:
            continue
        stop_lines[str(getattr(road, "id", ""))] = Vec2(
            sum(float(point.x) for point in points) / len(points),
            sum(float(point.y) for point in points) / len(points),
        )
    return stop_lines


class MetacarAdapter:
    """Adapt a single-vehicle MetaCar SceneAPI session to SimulatorAdapter."""

    def __init__(
        self,
        api: Any | None = None,
        *,
        control_builder: Callable[[ControlCommand], Any] = _build_vehicle_control,
    ) -> None:
        if api is None:
            try:
                from metacar import SceneAPI
            except ImportError as exc:
                raise RuntimeError(
                    "MetaCar is not installed in this Python environment. "
                    "Install the algorithm SDK requirements first."
                ) from exc
            api = SceneAPI()

        self._api = api
        self._control_builder = control_builder
        self._static_data: Any | None = None
        self._stream: Iterator[tuple[Any, Any]] | None = None
        self._last_observation: Observation | None = None
        self._previous_timestamp_s: float | None = None
        self._previous_speed_mps: float | None = None
        self._connected = False
        self._done = False
        self._closed = False
        self._stop_sign_lines_cache: tuple[Vec2, ...] = ()
        self._traffic_light_stop_lines_cache: dict[str, Vec2] = {}

    def reset(self) -> Observation:
        if self._closed:
            raise RuntimeError("MetacarAdapter cannot reset after it has been closed")
        if self._stream is not None:
            raise RuntimeError("MetacarAdapter supports one episode per instance")

        self._api.connect()
        self._connected = True
        self._static_data = self._api.get_scene_static_data()
        self._stop_sign_lines_cache = _stop_sign_lines(self._static_data)
        self._traffic_light_stop_lines_cache = _traffic_light_stop_lines(
            self._static_data
        )
        self._stream = iter(self._api.main_loop())
        self._done = False

        try:
            observation = self._next_observation()
        except StopIteration as exc:
            self._done = True
            raise RuntimeError("The MetaCar scene ended before sending vehicle data") from exc

        self._last_observation = observation
        return observation

    def step(self, command: ControlCommand) -> StepResult:
        if self._last_observation is None or self._stream is None:
            raise RuntimeError("reset() must be called before step()")
        if self._done:
            return StepResult(
                observation=self._last_observation,
                done=True,
                info={"reason": "episode_already_done"},
            )

        self._api.set_vehicle_control(self._control_builder(command))
        try:
            observation = self._next_observation()
        except (StopIteration, ConnectionError):
            self._done = True
            return StepResult(
                observation=self._last_observation,
                done=True,
                info={"reason": "scene_finished"},
            )

        self._last_observation = observation
        return StepResult(
            observation=observation,
            done=False,
            info={"scene_name": observation.metadata.get("scene_name")},
        )

    def close(self) -> None:
        if self._closed:
            return

        if self._connected:
            try:
                self._api.set_vehicle_control(
                    self._control_builder(ControlCommand(brake=1.0, gear="P"))
                )
            except Exception:
                pass

        close_stream = getattr(self._stream, "close", None)
        if callable(close_stream):
            close_stream()
        self._closed = True

    def _next_observation(self) -> Observation:
        if self._stream is None or self._static_data is None:
            raise RuntimeError("MetaCar scene stream has not been initialized")

        sim_car_msg, frames = next(self._stream)
        scene_status = sim_car_msg.scene_status
        timestamp_s = max(0.0, float(scene_status.used_time))
        speed_mps = max(0.0, float(sim_car_msg.main_vehicle.speed))

        acceleration_mps2 = 0.0
        if (
            self._previous_timestamp_s is not None
            and self._previous_speed_mps is not None
        ):
            dt_s = timestamp_s - self._previous_timestamp_s
            if dt_s > 0.0:
                acceleration_mps2 = (
                    speed_mps - self._previous_speed_mps
                ) / dt_s

        self._previous_timestamp_s = timestamp_s
        self._previous_speed_mps = speed_mps

        pose = sim_car_msg.pose_gnss
        (
            obstacle_clearance,
            obstacle_center_distance,
            obstacle_lateral,
        ) = _forward_obstacle_distances(sim_car_msg)
        return Observation(
            timestamp_s=timestamp_s,
            ego=EgoState(
                pose=Pose2D(
                    x=float(pose.pos_x),
                    y=float(pose.pos_y),
                    heading_rad=-radians(float(pose.ori_z)),
                ),
                speed_mps=speed_mps,
                acceleration_mps2=acceleration_mps2,
                length_m=float(
                    getattr(sim_car_msg.main_vehicle, "length", 0.0)
                ),
                width_m=float(
                    getattr(sim_car_msg.main_vehicle, "width", 0.0)
                ),
            ),
            route=_route_points(sim_car_msg, self._static_data),
            nearest_obstacle_distance_m=obstacle_clearance,
            forward_obstacle_center_distance_m=obstacle_center_distance,
            forward_obstacle_lateral_m=obstacle_lateral,
            traffic_lights=_traffic_lights(
                sim_car_msg,
                self._traffic_light_stop_lines_cache,
            ),
            stop_sign_lines=self._stop_sign_lines_cache,
            obstacles=_obstacles(sim_car_msg),
            target_point=_target_point(sim_car_msg, self._static_data),
            metadata={
                "adapter": "metacar",
                "scene_name": str(scene_status.sub_scene_name),
                "time_limit_s": float(scene_status.time_limit),
                "frames_received": len(frames),
                "gear": getattr(sim_car_msg.main_vehicle.gear, "name", None),
            },
        )
