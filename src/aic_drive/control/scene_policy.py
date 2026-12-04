from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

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
    emergency_target_gap_m: float = 5.6
    emergency_decel_mps2: float = 2.0
    emergency_max_brake: float = 0.08
    emergency_approach_speed_mps: float = 4.0
    straight_speed_mps: float = 8.0
    stop_speed_mps: float = 5.0
    follow_speed_mps: float = 4.5
    right_turn_speed_mps: float = 3.5
    u_turn_speed_mps: float = 3.0
    continuous_turn_speed_mps: float = 3.0
    ring_turn_speed_mps: float = 8.0
    ramp_speed_mps: float = 8.0
    u_turn_cross_track_gain_per_m: float = 3.0
    ring_cross_track_gain_per_m: float = 3.0
    complex_turn_cross_track_gain_per_m: float = 4.0
    ramp_cross_track_gain_per_m: float = 3.0
    ring_max_lateral_acceleration_mps2: float = 16.0
    ramp_max_lateral_acceleration_mps2: float = 10.0
    ring_curve_max_throttle: float = 0.24
    ramp_curve_max_throttle: float = 0.20
    ring_max_throttle: float = 0.35
    ramp_max_throttle: float = 0.30
    ring_throttle_speed_gain_per_mps: float = 0.10
    ramp_throttle_speed_gain_per_mps: float = 0.10
    ring_curve_lookahead_m: float = 3.0
    ramp_curve_lookahead_m: float = 4.0
    ramp_curvature_lookahead_m: float = 10.0
    ring_max_brake: float = 0.20
    ramp_max_brake: float = 0.20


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
        is_follow = "车辆跟随" in scene_name
        is_emergency_stop = "紧急停止" in scene_name
        normalized_scene_name = scene_name.casefold()
        is_ring_turn = "环形转弯" in normalized_scene_name
        is_ramp = "匝道行驶" in normalized_scene_name
        stop_at_route_end = (
            "连续场景" not in scene_name
            and not is_follow
            and not is_emergency_stop
            and not is_ring_turn
            and not is_ramp
        )

        if is_follow and gap is not None:
            if gap <= self.config.follow_gap_m:
                return ControlCommand(brake=1.0, gear="D")
            target_speed = min(
                target_speed,
                self.config.follow_max_speed_mps,
                self.config.follow_speed_gain
                * (gap - self.config.follow_gap_m),
            )
        elif is_emergency_stop and gap is not None:
            if (
                gap <= self.config.emergency_stop_gap_m
                and observation.ego.speed_mps <= 0.12
            ):
                return ControlCommand(brake=1.0, gear="P")
            available_distance = max(
                0.0,
                gap - self.config.emergency_target_gap_m,
            )
            target_speed = min(
                target_speed,
                self.config.emergency_approach_speed_mps,
                sqrt(
                    2.0
                    * self.config.emergency_decel_mps2
                    * available_distance
                ),
            )

        target_speed = _clamp(
            target_speed,
            0.0,
            self.follower.config.max_speed_mps,
        )
        stop_point = (
            observation.target_point
            if "车辆停止" in scene_name
            else None
        )
        if (
            "u型弯" in normalized_scene_name
            or "u 型弯" in normalized_scene_name
        ):
            cross_track_gain = self.config.u_turn_cross_track_gain_per_m
        elif is_ring_turn:
            cross_track_gain = self.config.ring_cross_track_gain_per_m
        elif "连续转弯" in normalized_scene_name:
            cross_track_gain = self.config.complex_turn_cross_track_gain_per_m
        elif is_ramp:
            cross_track_gain = self.config.ramp_cross_track_gain_per_m
        else:
            cross_track_gain = None
        max_brake = self.config.emergency_max_brake if is_emergency_stop else None
        if is_ring_turn:
            max_brake = self.config.ring_max_brake
        elif is_ramp:
            max_brake = self.config.ramp_max_brake
        throttle_speed_gain = (
            self.config.ring_throttle_speed_gain_per_mps
            if is_ring_turn
            else (
                self.config.ramp_throttle_speed_gain_per_mps
                if is_ramp
                else None
            )
        )
        max_throttle = (
            self.config.ring_max_throttle
            if is_ring_turn
            else self.config.ramp_max_throttle if is_ramp else None
        )
        return self.follower.step(
            observation,
            target_speed_mps=target_speed,
            stop_at_route_end=stop_at_route_end,
            stop_point=stop_point,
            cross_track_gain_per_m=cross_track_gain,
            max_brake=max_brake,
            throttle_speed_gain_per_mps=throttle_speed_gain,
            max_throttle=max_throttle,
            curvature_lookahead_m=(
                self.config.ramp_curvature_lookahead_m if is_ramp else None
            ),
            max_lateral_acceleration_mps2=(
                self.config.ring_max_lateral_acceleration_mps2
                if is_ring_turn
                else (
                    self.config.ramp_max_lateral_acceleration_mps2
                    if is_ramp
                    else None
                )
            ),
            curve_max_throttle=(
                self.config.ring_curve_max_throttle
                if is_ring_turn
                else (
                    self.config.ramp_curve_max_throttle
                    if is_ramp
                    else None
                )
            ),
            curve_lookahead_m=(
                self.config.ring_curve_lookahead_m
                if is_ring_turn
                else (
                    self.config.ramp_curve_lookahead_m
                    if is_ramp
                    else None
                )
            ),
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
        if "连续转弯" in normalized:
            return self.config.continuous_turn_speed_mps
        if "环形转弯" in normalized:
            return self.config.ring_turn_speed_mps
        if "匝道行驶" in normalized:
            return self.config.ramp_speed_mps
        if "车辆直行" in normalized:
            return self.config.straight_speed_mps
        return self.follower.config.max_speed_mps
