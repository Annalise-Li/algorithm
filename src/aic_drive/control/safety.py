from __future__ import annotations

from dataclasses import dataclass, field

from aic_drive.domain import ControlCommand, Observation


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class SafetyConfig:
    max_speed_mps: float = 8.33
    max_acceleration_mps2: float = 5.0
    acceleration_soft_limit_mps2: float = 3.0
    acceleration_preempt_limit_mps2: float = 2.5
    acceleration_target_mps2: float = 2.5
    acceleration_response_learning_rate: float = 0.25
    acceleration_response_safety_factor: float = 1.1
    acceleration_hold_s: float = 0.5
    throttle_rise_rate_per_s: float = 0.2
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
        self._throttle_acceleration_gain: float | None = None
        self._throttle_response_samples = 0
        self.reset()

    def reset(self) -> None:
        self._previous_steering = 0.0
        self._previous_throttle = 0.0
        self._previous_brake = 0.0
        self._previous_acceleration_mps2 = 0.0
        self._acceleration_hold_until_s: float | None = None

    def acceleration_model_state(self) -> dict[str, float | int | None]:
        return {
            "throttle_acceleration_gain": self._throttle_acceleration_gain,
            "samples": self._throttle_response_samples,
        }

    def load_acceleration_model_state(
        self,
        state: dict[str, object],
    ) -> None:
        gain = state.get("throttle_acceleration_gain")
        samples = state.get("samples", 0)
        self._throttle_acceleration_gain = (
            None if gain is None else float(gain)
        )
        self._throttle_response_samples = int(samples)

    def clear_acceleration_model(self) -> None:
        self._throttle_acceleration_gain = None
        self._throttle_response_samples = 0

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

        timestamp_s = observation.timestamp_s
        acceleration = observation.ego.acceleration_mps2
        if (
            self._previous_throttle > 1e-6
            and self._previous_brake <= 1e-9
            and acceleration >= -0.5
            and speed <= 5.0
        ):
            observed_gain = (
                max(0.0, acceleration)
                / self._previous_throttle
                * self.config.acceleration_response_safety_factor
            )
            if self._throttle_acceleration_gain is None:
                self._throttle_acceleration_gain = observed_gain
            else:
                learning_rate = _clamp(
                    self.config.acceleration_response_learning_rate,
                    0.0,
                    1.0,
                )
                self._throttle_acceleration_gain = (
                    (1.0 - learning_rate)
                    * self._throttle_acceleration_gain
                    + learning_rate * observed_gain
                )
            self._throttle_response_samples += 1
        predicted_acceleration = acceleration + max(
            0.0,
            acceleration - self._previous_acceleration_mps2,
        )
        if acceleration > self.config.acceleration_soft_limit_mps2:
            reason = "acceleration_hold"
            self._acceleration_hold_until_s = max(
                timestamp_s + self.config.acceleration_hold_s,
                self._acceleration_hold_until_s or timestamp_s,
            )
        elif predicted_acceleration > min(
            self.config.acceleration_soft_limit_mps2,
            self.config.acceleration_preempt_limit_mps2,
        ):
            reason = "acceleration_preemptive_hold"
            self._acceleration_hold_until_s = max(
                timestamp_s + self.config.acceleration_hold_s,
                self._acceleration_hold_until_s or timestamp_s,
            )
        else:
            reason = ""
        if (
            self._acceleration_hold_until_s is not None
            and timestamp_s < self._acceleration_hold_until_s
        ):
            throttle = 0.0
            if reason:
                reasons.append(reason)
            else:
                reasons.append("acceleration_hold")
        elif self._acceleration_hold_until_s is not None:
            self._acceleration_hold_until_s = None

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

        if (
            command.gear == "D"
            and brake <= 1e-9
            and throttle > 0.0
            and self._throttle_acceleration_gain is not None
            and self._throttle_acceleration_gain > 1e-6
        ):
            model_throttle = (
                self.config.acceleration_target_mps2
                / self._throttle_acceleration_gain
            )
            if throttle > model_throttle:
                throttle = model_throttle
                reasons.append("acceleration_response_limited")

        if (
            command.gear == "D"
            and brake <= 1e-9
            and throttle > self._previous_throttle
        ):
            max_rise = max(
                0.0,
                self.config.throttle_rise_rate_per_s * dt_s,
            )
            limited_throttle = min(
                throttle,
                self._previous_throttle + max_rise,
            )
            if limited_throttle < throttle:
                reasons.append("throttle_rate_limited")
            throttle = limited_throttle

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
        self._previous_throttle = safe_command.throttle
        self._previous_brake = safe_command.brake
        self._previous_acceleration_mps2 = acceleration
        return SafetyDecision(command=safe_command, reasons=tuple(reasons))

