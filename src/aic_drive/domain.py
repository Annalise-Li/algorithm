from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Any, Mapping


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float

    def distance_to(self, other: "Vec2") -> float:
        return hypot(self.x - other.x, self.y - other.y)

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Vec2":
        return cls(x=float(data["x"]), y=float(data["y"]))


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    heading_rad: float

    @property
    def position(self) -> Vec2:
        return Vec2(self.x, self.y)

    def to_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "heading_rad": self.heading_rad,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Pose2D":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            heading_rad=float(data["heading_rad"]),
        )


@dataclass(frozen=True)
class EgoState:
    pose: Pose2D
    speed_mps: float
    acceleration_mps2: float = 0.0
    length_m: float = 0.0
    width_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": self.pose.to_dict(),
            "speed_mps": self.speed_mps,
            "acceleration_mps2": self.acceleration_mps2,
            "length_m": self.length_m,
            "width_m": self.width_m,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EgoState":
        return cls(
            pose=Pose2D.from_dict(data["pose"]),
            speed_mps=float(data["speed_mps"]),
            acceleration_mps2=float(data.get("acceleration_mps2", 0.0)),
            length_m=float(data.get("length_m", 0.0)),
            width_m=float(data.get("width_m", 0.0)),
        )


@dataclass(frozen=True)
class TrafficLightObservation:
    road_id: str
    position: Vec2
    straight_state: str
    left_state: str
    right_state: str
    straight_remaining_s: float = 0.0
    left_remaining_s: float = 0.0
    right_remaining_s: float = 0.0
    stop_line: Vec2 | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "road_id": self.road_id,
            "position": self.position.to_dict(),
            "straight_state": self.straight_state,
            "left_state": self.left_state,
            "right_state": self.right_state,
            "straight_remaining_s": self.straight_remaining_s,
            "left_remaining_s": self.left_remaining_s,
            "right_remaining_s": self.right_remaining_s,
            "stop_line": (
                self.stop_line.to_dict()
                if self.stop_line is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrafficLightObservation":
        return cls(
            road_id=str(data.get("road_id", "")),
            position=Vec2.from_dict(data["position"]),
            straight_state=str(data.get("straight_state", "UNKNOWN")),
            left_state=str(data.get("left_state", "UNKNOWN")),
            right_state=str(data.get("right_state", "UNKNOWN")),
            straight_remaining_s=float(data.get("straight_remaining_s", 0.0)),
            left_remaining_s=float(data.get("left_remaining_s", 0.0)),
            right_remaining_s=float(data.get("right_remaining_s", 0.0)),
            stop_line=(
                Vec2.from_dict(data["stop_line"])
                if data.get("stop_line") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class ObstacleObservation:
    id: int
    kind: str
    position: Vec2
    heading_rad: float = 0.0
    length_m: float = 0.0
    width_m: float = 0.0
    velocity_mps: Vec2 = Vec2(0.0, 0.0)
    extra_info: str = ""

    @property
    def speed_mps(self) -> float:
        return hypot(self.velocity_mps.x, self.velocity_mps.y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "position": self.position.to_dict(),
            "heading_rad": self.heading_rad,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "velocity_mps": self.velocity_mps.to_dict(),
            "extra_info": self.extra_info,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObstacleObservation":
        return cls(
            id=int(data["id"]),
            kind=str(data.get("kind", "UNKNOWN")),
            position=Vec2.from_dict(data["position"]),
            heading_rad=float(data.get("heading_rad", 0.0)),
            length_m=float(data.get("length_m", 0.0)),
            width_m=float(data.get("width_m", 0.0)),
            velocity_mps=Vec2.from_dict(
                data.get("velocity_mps", {"x": 0.0, "y": 0.0})
            ),
            extra_info=str(data.get("extra_info", "")),
        )


@dataclass(frozen=True)
class Observation:
    timestamp_s: float
    ego: EgoState
    route: tuple[Vec2, ...] = ()
    nearest_obstacle_distance_m: float | None = None
    forward_obstacle_center_distance_m: float | None = None
    forward_obstacle_lateral_m: float | None = None
    traffic_lights: tuple[TrafficLightObservation, ...] = ()
    stop_sign_lines: tuple[Vec2, ...] = ()
    obstacles: tuple[ObstacleObservation, ...] = ()
    target_point: Vec2 | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": self.timestamp_s,
            "ego": self.ego.to_dict(),
            "route": [point.to_dict() for point in self.route],
            "nearest_obstacle_distance_m": self.nearest_obstacle_distance_m,
            "forward_obstacle_center_distance_m": self.forward_obstacle_center_distance_m,
            "forward_obstacle_lateral_m": self.forward_obstacle_lateral_m,
            "traffic_lights": [
                light.to_dict() for light in self.traffic_lights
            ],
            "stop_sign_lines": [
                point.to_dict() for point in self.stop_sign_lines
            ],
            "obstacles": [
                obstacle.to_dict() for obstacle in self.obstacles
            ],
            "target_point": (
                self.target_point.to_dict()
                if self.target_point is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Observation":
        return cls(
            timestamp_s=float(data["timestamp_s"]),
            ego=EgoState.from_dict(data["ego"]),
            route=tuple(Vec2.from_dict(point) for point in data.get("route", [])),
            nearest_obstacle_distance_m=(
                float(data["nearest_obstacle_distance_m"])
                if data.get("nearest_obstacle_distance_m") is not None
                else None
            ),
            forward_obstacle_center_distance_m=(
                float(data["forward_obstacle_center_distance_m"])
                if data.get("forward_obstacle_center_distance_m") is not None
                else None
            ),
            forward_obstacle_lateral_m=(
                float(data["forward_obstacle_lateral_m"])
                if data.get("forward_obstacle_lateral_m") is not None
                else None
            ),
            traffic_lights=tuple(
                TrafficLightObservation.from_dict(light)
                for light in data.get("traffic_lights", [])
            ),
            stop_sign_lines=tuple(
                Vec2.from_dict(point)
                for point in data.get("stop_sign_lines", [])
            ),
            obstacles=tuple(
                ObstacleObservation.from_dict(obstacle)
                for obstacle in data.get("obstacles", [])
            ),
            target_point=(
                Vec2.from_dict(data["target_point"])
                if data.get("target_point") is not None
                else None
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ControlCommand:
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: str = "D"
    emergency_stop: bool = False
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    hazard_lights_on: bool = False
    headlights_on: bool = False

    def __post_init__(self) -> None:
        if self.gear not in {"D", "N", "R", "P"}:
            raise ValueError(f"unsupported gear: {self.gear}")
        object.__setattr__(self, "throttle", _clamp(self.throttle, 0.0, 1.0))
        object.__setattr__(self, "brake", _clamp(self.brake, 0.0, 1.0))
        object.__setattr__(self, "steering", _clamp(self.steering, -1.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "throttle": self.throttle,
            "brake": self.brake,
            "steering": self.steering,
            "gear": self.gear,
            "emergency_stop": self.emergency_stop,
            "left_blinker_on": self.left_blinker_on,
            "right_blinker_on": self.right_blinker_on,
            "hazard_lights_on": self.hazard_lights_on,
            "headlights_on": self.headlights_on,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ControlCommand":
        return cls(
            throttle=float(data.get("throttle", 0.0)),
            brake=float(data.get("brake", 0.0)),
            steering=float(data.get("steering", 0.0)),
            gear=str(data.get("gear", "D")),
            emergency_stop=bool(data.get("emergency_stop", False)),
            left_blinker_on=bool(data.get("left_blinker_on", False)),
            right_blinker_on=bool(data.get("right_blinker_on", False)),
            hazard_lights_on=bool(data.get("hazard_lights_on", False)),
            headlights_on=bool(data.get("headlights_on", False)),
        )


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    done: bool
    reward: float = 0.0
    info: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "done": self.done,
            "reward": self.reward,
            "info": dict(self.info),
        }

