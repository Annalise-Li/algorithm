from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, cos, sin

from aic_drive.control.geometry import normalize_angle, point_at_lookahead
from aic_drive.domain import ControlCommand, Observation


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class PurePursuitConfig:
    wheelbase_m: float = 2.7
    max_steering_rad: float = 0.6
    lookahead_min_m: float = 4.0
    lookahead_max_m: float = 12.0
    lookahead_speed_gain_s: float = 0.8
    max_speed_mps: float = 8.33
    throttle_gain: float = 0.5
    brake_gain: float = 0.8


class PurePursuitController:
    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.config = config or PurePursuitConfig()
        self._route = ()

    def reset(self, observation: Observation) -> None:
        self._route = observation.route

    def step(self, observation: Observation) -> ControlCommand:
        route = observation.route or self._route
        if len(route) < 2:
            return ControlCommand(brake=1.0, gear="D")

        speed = max(0.0, observation.ego.speed_mps)
        lookahead = _clamp(
            self.config.lookahead_min_m
            + self.config.lookahead_speed_gain_s * speed,
            self.config.lookahead_min_m,
            self.config.lookahead_max_m,
        )
        target = point_at_lookahead(
            route,
            observation.ego.pose.position,
            lookahead,
        )
        if target is None:
            return ControlCommand(brake=1.0, gear="D")

        pose = observation.ego.pose
        dx = target.x - pose.x
        dy = target.y - pose.y
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        local_x = cos_heading * dx + sin_heading * dy
        local_y = -sin_heading * dx + cos_heading * dy
        alpha = normalize_angle(atan2(local_y, local_x))

        distance_sq = max(local_x * local_x + local_y * local_y, 1e-9)
        curvature = 2.0 * local_y / distance_sq
        steering_angle = atan(self.config.wheelbase_m * curvature)
        steering = _clamp(
            steering_angle / self.config.max_steering_rad,
            -1.0,
            1.0,
        )

        desired_speed = self.config.max_speed_mps
        speed_error = desired_speed - speed
        throttle = _clamp(speed_error * self.config.throttle_gain, 0.0, 1.0)
        brake = _clamp(-speed_error * self.config.brake_gain, 0.0, 1.0)

        # A large heading error at speed should reduce throttle before turning.
        if abs(alpha) > 1.0 and speed > 2.0:
            throttle *= 0.25

        return ControlCommand(
            throttle=throttle,
            brake=brake,
            steering=steering,
            gear="D",
        )

