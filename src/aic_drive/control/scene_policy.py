from __future__ import annotations

from dataclasses import dataclass

from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.domain import ControlCommand, Observation

SUPPORTED_BASIC_SCENES = (
    "车辆直行",
    "车辆停止",
    "车辆跟随",
    "车辆紧急停止",
    "直角转弯",
    "U型弯",
)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class ScenePolicyConfig:
    follow_gap_m: float = 5.0
    follow_speed_gain: float = 0.8
    follow_max_speed_mps: float = 6.0
    emergency_stop_gap_m: float = 5.2
    emergency_approach_speed_mps: float = 4.0
    straight_speed_mps: float = 8.0
    stop_speed_mps: float = 5.0
    follow_speed_mps: float = 4.5
    right_turn_speed_mps: float = 3.5
    u_turn_speed_mps: float = 4.0


class SceneAwareController:
    """Map scene-level driving rules onto the shared path follower."""

    def __init__(
        self,
        follower: PurePursuitController | None = None,
        config: ScenePolicyConfig | None = None,
    ) -> None:
        self.follower = follower or PurePursuitController()
        self.config = config or ScenePolicyConfig()
        self._scene_name = ""

    def reset(self, observation: Observation) -> None:
        self.follower.reset(observation)
        self._scene_name = str(observation.metadata.get("scene_name", ""))

    def step(self, observation: Observation) -> ControlCommand:
        scene_name = str(observation.metadata.get("scene_name", self._scene_name))
        gap = observation.forward_obstacle_center_distance_m
        target_speed = self._scene_speed(scene_name)
        stop_at_route_end = "连续场景" not in scene_name

        if "车辆跟随" in scene_name and gap is not None:
            if gap <= self.config.follow_gap_m:
                return ControlCommand(brake=1.0, gear="D")
            target_speed = min(
                target_speed,
                self.config.follow_max_speed_mps,
                self.config.follow_speed_gain
                * (gap - self.config.follow_gap_m),
            )
        elif "紧急停止" in scene_name and gap is not None:
            if gap <= self.config.emergency_stop_gap_m:
                return ControlCommand(brake=1.0, gear="D")
            target_speed = min(
                target_speed,
                self.config.emergency_approach_speed_mps,
            )

        target_speed = _clamp(
            target_speed,
            0.0,
            self.follower.config.max_speed_mps,
        )
        return self.follower.step(
            observation,
            target_speed_mps=target_speed,
            stop_at_route_end=stop_at_route_end,
        )

    def _scene_speed(self, scene_name: str) -> float:
        normalized = scene_name.casefold()
        if "紧急停止" in normalized:
            return self.config.emergency_approach_speed_mps
        if "车辆跟随" in normalized:
            return self.config.follow_speed_mps
        if "车辆停止" in normalized:
            return self.config.stop_speed_mps
        if "直角转弯" in normalized:
            return self.config.right_turn_speed_mps
        if "u型弯" in normalized or "u 型弯" in normalized:
            return self.config.u_turn_speed_mps
        if "车辆直行" in normalized:
            return self.config.straight_speed_mps
        return self.follower.config.max_speed_mps
