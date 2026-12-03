from __future__ import annotations

from math import cos, sin, tan

from aic_drive.domain import ControlCommand, EgoState, Observation, Pose2D, StepResult, Vec2


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


class MockBicycleAdapter:
    """Small kinematic simulator used to test the runtime without the official SDK."""

    def __init__(
        self,
        route: tuple[Vec2, ...] | None = None,
        dt_s: float = 0.1,
        wheelbase_m: float = 2.7,
        max_steering_rad: float = 0.6,
        max_accel_mps2: float = 2.5,
        max_decel_mps2: float = 5.0,
        max_speed_mps: float = 12.0,
    ) -> None:
        self.route = route or tuple(Vec2(x, 0.0) for x in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0))
        self.dt_s = dt_s
        self.wheelbase_m = wheelbase_m
        self.max_steering_rad = max_steering_rad
        self.max_accel_mps2 = max_accel_mps2
        self.max_decel_mps2 = max_decel_mps2
        self.max_speed_mps = max_speed_mps
        self._time_s = 0.0
        self._pose = Pose2D(x=0.0, y=0.0, heading_rad=0.0)
        self._speed_mps = 0.0
        self._acceleration_mps2 = 0.0
        self._done = False

    def _observation(self) -> Observation:
        return Observation(
            timestamp_s=self._time_s,
            ego=EgoState(
                pose=self._pose,
                speed_mps=self._speed_mps,
                acceleration_mps2=self._acceleration_mps2,
            ),
            route=self.route,
            nearest_obstacle_distance_m=None,
            metadata={"adapter": "mock_bicycle"},
        )

    def reset(self) -> Observation:
        self._time_s = 0.0
        self._pose = Pose2D(x=self.route[0].x, y=self.route[0].y, heading_rad=0.0)
        self._speed_mps = 0.0
        self._acceleration_mps2 = 0.0
        self._done = False
        return self._observation()

    def step(self, command: ControlCommand) -> StepResult:
        if self._done:
            return StepResult(
                observation=self._observation(),
                done=True,
                reward=0.0,
                info={"reason": "episode_already_done"},
            )

        if command.emergency_stop:
            acceleration = -self.max_decel_mps2
        else:
            acceleration = (
                command.throttle * self.max_accel_mps2
                - command.brake * self.max_decel_mps2
            )

        next_speed = _clamp(
            self._speed_mps + acceleration * self.dt_s,
            0.0,
            self.max_speed_mps,
        )
        actual_acceleration = (next_speed - self._speed_mps) / self.dt_s
        steering_angle = command.steering * self.max_steering_rad
        yaw_rate = next_speed / self.wheelbase_m * tan(steering_angle)
        next_heading = self._pose.heading_rad + yaw_rate * self.dt_s
        next_x = self._pose.x + next_speed * cos(next_heading) * self.dt_s
        next_y = self._pose.y + next_speed * sin(next_heading) * self.dt_s

        self._speed_mps = next_speed
        self._acceleration_mps2 = actual_acceleration
        self._pose = Pose2D(x=next_x, y=next_y, heading_rad=next_heading)
        self._time_s += self.dt_s

        final_distance = (
            (self._pose.x - self.route[-1].x) ** 2
            + (self._pose.y - self.route[-1].y) ** 2
        ) ** 0.5
        self._done = final_distance <= 1.0 or self._time_s >= 120.0

        return StepResult(
            observation=self._observation(),
            done=self._done,
            reward=1.0 if self._done and final_distance <= 1.0 else 0.0,
            info={
                "reason": "target_reached" if final_distance <= 1.0 else "timeout",
                "final_distance_m": final_distance,
            },
        )

    def close(self) -> None:
        return None

