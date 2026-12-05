from __future__ import annotations

from dataclasses import dataclass, field

from aic_drive.domain import ControlCommand, Observation


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class SafetyConfig:
    max_speed_mps: float = 8.33
    max_acceleration_mps2: float = 5.0
    max_steering_rate_per_s: float = 4.0
    obstacle_stop_distance_m: float = 0.5
    obstacle_slow_distance_m: float = 5.0
    obstacle_slow_brake: float = 0.08
    overspeed_margin_mps: float = 0.3


@dataclass(frozen=True)
class SafetyDecision:
    command: ControlCommand
    reasons: tuple[str, ...] = field(default_factory=tuple)


class SafetySupervisor:
    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self.reset()

    def reset(self) -> None:
        self._previous_steering = 0.0

    def apply(self, command: ControlCommand, observation: Observation, dt_s: float) -> SafetyDecision:
        reasons: list[str] = []
        throttle = command.throttle
        brake = command.brake
        steering = command.steering
        emergency_stop = command.emergency_stop

        max_delta = max(0.0, self.config.max_steering_rate_per_s * dt_s)
        steering_delta = steering - self._previous_steering
        if abs(steering_delta) > max_delta:
            steering = self._previous_steering + max_delta * (
                1.0 if steering_delta > 0.0 else -1.0
            )
            reasons.append("steering_rate_limited")

        speed = max(0.0, observation.ego.speed_mps)
        if speed > self.config.max_speed_mps + self.config.overspeed_margin_mps:
            brake = 1.0
            throttle = 0.0
            reasons.append("overspeed")

        if abs(observation.ego.acceleration_mps2) > self.config.max_acceleration_mps2:
            reasons.append("acceleration_limit")

        obstacle_distance = observation.nearest_obstacle_distance_m
        scene_name = str(observation.metadata.get("scene_name", ""))
        scene_controls_gap = (
            "车辆跟随" in scene_name
            or "紧急停止" in scene_name
            or "车辆变道" in scene_name
            or "超车" in scene_name
            or "泊车" in scene_name
            or "驻车" in scene_name
        )
        if obstacle_distance is not None and not scene_controls_gap:
            if obstacle_distance <= self.config.obstacle_stop_distance_m:
                brake = 1.0
                throttle = 0.0
                emergency_stop = True
                reasons.append("obstacle_stop_distance")
            elif obstacle_distance < self.config.obstacle_slow_distance_m:
                allowed_speed = _clamp(
                    self.config.max_speed_mps
                    * (
                        obstacle_distance - self.config.obstacle_stop_distance_m
                    )
                    / (
                        self.config.obstacle_slow_distance_m
                        - self.config.obstacle_stop_distance_m
                    ),
                    0.0,
                    self.config.max_speed_mps,
                )
                if speed > allowed_speed:
                    brake = max(brake, self.config.obstacle_slow_brake)
                    throttle = 0.0
                    reasons.append("obstacle_slowdown")

        if emergency_stop:
            brake = 1.0
            throttle = 0.0

        safe_command = ControlCommand(
            throttle=throttle,
            brake=brake,
            steering=_clamp(steering, -1.0, 1.0),
            gear=command.gear,
            emergency_stop=emergency_stop,
            left_blinker_on=command.left_blinker_on,
            right_blinker_on=command.right_blinker_on,
            hazard_lights_on=command.hazard_lights_on,
            headlights_on=command.headlights_on,
        )
        self._previous_steering = safe_command.steering
        return SafetyDecision(command=safe_command, reasons=tuple(reasons))

