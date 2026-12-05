from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, sin, sqrt

from aic_drive.control.geometry import (
    bearing_to_target,
    normalize_angle,
    offset_polyline,
    path_remaining_distance,
    point_at_lookahead,
    project_point_to_polyline,
)
from aic_drive.control.post19_scene_policy import Post19SceneController
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.domain import (
    ControlCommand,
    Observation,
    TrafficLightObservation,
    Vec2,
)

SUPPORTED_BASIC_SCENES = (
    "车辆直行",
    "车辆停止",
    "车辆跟随",
    "车辆紧急停止",
    "直角转弯",
    "U型弯",
)

_NON_PHYSICAL_OBSTACLE_KINDS = {
    "PARKING_SLOT",
    "ROAD_MARK",
    "SPEED_LIMIT_SIGN",
    "TRAFFIC_LIGHT",
    "TRAFFIC_SIGN",
}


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
    speed_limit_scene_speed_mps: float = 5.0
    lane_change_speed_mps: float = 5.5
    roundabout_speed_mps: float = 5.2
    overtake_speed_mps: float = 5.5
    complex_overtake_speed_mps: float = 5.5
    parking_speed_mps: float = 3.5
    t_junction_speed_mps: float = 2.2
    crossroad_speed_mps: float = 4.5
    unprotected_left_speed_mps: float = 3.2
    auxiliary_road_speed_mps: float = 4.5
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
    lane_change_cross_track_gain_per_m: float = 2.0
    roundabout_cross_track_gain_per_m: float = 0.0
    overtake_cross_track_gain_per_m: float = 0.3
    auxiliary_road_cross_track_gain_per_m: float = 2.0
    roundabout_max_lateral_acceleration_mps2: float = 10.0
    auxiliary_road_max_lateral_acceleration_mps2: float = 3.0
    roundabout_curve_max_throttle: float = 0.20
    auxiliary_road_curve_max_throttle: float = 0.08
    lane_change_signal_duration_s: float = 6.0
    overtake_trigger_gap_m: float = 30.0
    overtake_lateral_tolerance_m: float = 1.5
    overtake_lane_offset_m: float = 4.0
    overtake_offset_rate_mps: float = 1.0
    overtake_min_hold_s: float = 5.0
    overtake_return_s: float = 2.0
    overtake_merge_zone_m: float = 15.0
    overtake_throttle_speed_gain_per_mps: float = 0.14
    overtake_max_throttle: float = 0.20
    overtake_curve_max_throttle: float = 0.15
    overtake_return_max_throttle: float = 0.025
    overtake_return_lateral_rate_mps: float = 2.0
    complex_overtake_extra_lane_offset_m: float = 10.0
    complex_overtake_blocked_gap_m: float = 20.0
    complex_overtake_clear_hold_s: float = 0.5
    roundabout_curve_lookahead_m: float = 5.0
    auxiliary_road_curve_lookahead_m: float = 4.0
    roundabout_curvature_lookahead_m: float = 12.0
    auxiliary_road_curvature_lookahead_m: float = 10.0
    roundabout_max_brake: float = 0.15
    auxiliary_road_max_brake: float = 0.15
    roundabout_throttle_speed_gain_per_mps: float = 0.12
    roundabout_max_throttle: float = 0.40
    corner_steering_throttle_threshold: float = 0.30
    corner_steering_release_threshold: float = 0.10
    corner_steering_max_throttle: float = 0.025
    t_junction_corner_max_throttle: float = 0.0
    parking_cross_track_gain_per_m: float = 1.0
    t_junction_cross_track_gain_per_m: float = 1.0
    t_junction_creep_speed_mps: float = 0.8
    t_junction_max_steering: float = 0.8
    t_junction_max_throttle: float = 0.005
    t_junction_creep_throttle: float = 0.005
    intersection_cross_track_gain_per_m: float = 2.0
    unprotected_left_cross_track_gain_per_m: float = 2.5
    intersection_max_lateral_acceleration_mps2: float = 4.0
    t_junction_max_lateral_acceleration_mps2: float = 3.0
    unprotected_left_max_lateral_acceleration_mps2: float = 3.5
    intersection_curve_max_throttle: float = 0.08
    t_junction_curve_max_throttle: float = 0.06
    t_junction_curve_lookahead_m: float = 5.0
    intersection_curve_lookahead_m: float = 4.5
    parking_max_brake: float = 0.35
    parking_route_end_decel_mps2: float = 1.2
    parking_stop_tolerance_m: float = 0.25
    parking_stop_speed_mps: float = 0.20
    parking_terminal_approach_m: float = 2.0
    parking_complete_tolerance_m: float = 0.15
    slope_parking_stop_compensation_m: float = 0.4
    slope_parking_speed_mps: float = 2.0
    slope_parking_stop_tolerance_m: float = 0.6
    slope_parking_complete_tolerance_m: float = 0.5
    slope_parking_curve_lookahead_m: float = 5.0
    slope_parking_throttle_speed_gain_per_mps: float = 0.10
    slope_parking_max_throttle: float = 0.20
    slope_parking_curve_max_throttle: float = 0.12
    slope_parking_max_lateral_acceleration_mps2: float = 4.0
    parking_avoidance_max_offset_m: float = 6.0
    parking_avoidance_step_m: float = 0.5
    parking_avoidance_taper_in_m: float = 2.0
    parking_avoidance_taper_out_m: float = 1.0
    parking_path_spacing_m: float = 0.5
    parking_default_ego_width_m: float = 1.8
    intersection_max_brake: float = 0.40
    traffic_light_slowdown_m: float = 30.0
    traffic_light_stop_m: float = 2.5
    traffic_light_decel_mps2: float = 1.0
    traffic_light_green_margin_s: float = 0.0
    traffic_light_launch_max_throttle: float = 0.005
    traffic_light_launch_release_speed_mps: float = 2.5
    crossroad_max_throttle: float = 0.02
    intersection_hold_brake: float = 0.08
    stop_sign_slowdown_m: float = 12.0
    stop_sign_stop_m: float = 2.0
    stop_sign_decel_mps2: float = 1.8
    stop_sign_hold_s: float = 1.0


class SceneAwareController:
    """Map scene-level driving rules onto the shared path follower."""

    def __init__(
        self,
        follower: PurePursuitController | None = None,
        config: ScenePolicyConfig | None = None,
        post19_controller: Post19SceneController | None = None,
    ) -> None:
        self.follower = follower or PurePursuitController()
        self.config = config or ScenePolicyConfig()
        self.post19_controller = post19_controller or Post19SceneController()
        self._scene_name = ""
        self._overtake_active = False
        self._overtake_started_s = 0.0
        self._overtake_return_started_s: float | None = None
        self._overtake_extra_lane_started_s: float | None = None
        self._overtake_clear_started_s: float | None = None
        self._corner_steering_throttle_active = False
        self._traffic_light_launch_throttle_active = False
        self._parking_complete = False
        self._parking_avoidance_offset_m: float | None = None
        self._active_stop_sign: Vec2 | None = None
        self._stop_sign_hold_started_s: float | None = None
        self._handled_stop_signs: set[Vec2] = set()

    def reset(self, observation: Observation) -> None:
        self.follower.reset(observation)
        self.post19_controller.reset(observation)
        self._scene_name = str(observation.metadata.get("scene_name", ""))
        self._overtake_active = False
        self._overtake_started_s = 0.0
        self._overtake_return_started_s = None
        self._overtake_extra_lane_started_s = None
        self._overtake_clear_started_s = None
        self._corner_steering_throttle_active = False
        self._traffic_light_launch_throttle_active = False
        self._parking_complete = False
        self._parking_avoidance_offset_m = None
        self._active_stop_sign = None
        self._stop_sign_hold_started_s = None
        self._handled_stop_signs.clear()

    def step(self, observation: Observation) -> ControlCommand:
        scene_name = str(observation.metadata.get("scene_name", self._scene_name))
        if self.post19_controller.supports(scene_name):
            return self.post19_controller.step(observation, self.follower)
        gap = observation.forward_obstacle_center_distance_m
        target_speed = self._scene_speed(scene_name)
        is_follow = "车辆跟随" in scene_name
        is_emergency_stop = "紧急停止" in scene_name
        normalized_scene_name = scene_name.casefold()
        is_ring_turn = "环形转弯" in normalized_scene_name
        is_ramp = "匝道行驶" in normalized_scene_name
        is_lane_change = "车辆变道" in normalized_scene_name
        is_roundabout = "环岛" in normalized_scene_name
        is_overtake = "超车" in normalized_scene_name
        is_auxiliary_road = "辅路" in normalized_scene_name
        is_parking = "驻车" in normalized_scene_name or "泊车" in normalized_scene_name
        is_slope_parking = "斜坡泊车" in normalized_scene_name
        is_t_junction = "丁字路口" in normalized_scene_name
        is_crossroad = "十字路口" in normalized_scene_name
        is_unprotected_left = "无保护左转" in normalized_scene_name
        is_intersection = is_t_junction or is_crossroad or is_unprotected_left
        if is_parking and observation.target_point is not None:
            target_distance = observation.ego.pose.position.distance_to(
                observation.target_point
            )
            if (
                self._parking_complete
                or (
                    target_distance
                    <= (
                        self.config.slope_parking_complete_tolerance_m
                        if is_slope_parking
                        else self.config.parking_complete_tolerance_m
                    )
                    and observation.ego.speed_mps
                    <= self.config.parking_stop_speed_mps
                )
            ):
                self._parking_complete = True
                return ControlCommand(brake=1.0, gear="P")
        stop_at_route_end = (
            "连续场景" not in scene_name
            and not is_follow
            and not is_emergency_stop
            and not is_ring_turn
            and not is_ramp
            and not is_overtake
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
        if is_slope_parking:
            target_speed = min(
                target_speed,
                self.config.slope_parking_speed_mps,
            )
        control_observation = observation
        if is_parking and observation.target_point is not None:
            parking_route = self._route_to_target(
                observation.route,
                observation.target_point,
                observation.ego.pose.position,
            )
            parking_route = self._parking_avoidance_route(
                observation,
                parking_route,
                observation.target_point,
            )
            if parking_route is None:
                return ControlCommand(brake=1.0, gear="D")
            if parking_route is not observation.route:
                control_observation = replace(
                    observation,
                    route=parking_route,
                )
        left_blinker_on = False
        right_blinker_on = False
        returning = False
        hold_for_intersection = False
        traffic_light_hold = False
        if is_overtake:
            self._update_overtake_state(
                observation,
                trigger_gap_m=self.config.overtake_trigger_gap_m,
            )
            if self._overtake_active:
                elapsed_s = max(
                    0.0,
                    observation.timestamp_s - self._overtake_started_s,
                )
                lateral = observation.forward_obstacle_lateral_m
                remaining_m = path_remaining_distance(
                    observation.route,
                    observation.ego.pose.position,
                )
                if (
                    self._overtake_return_started_s is None
                    and elapsed_s >= self.config.overtake_min_hold_s
                ):
                    if "复杂路况超车" in scene_name:
                        if gap is None:
                            if self._overtake_clear_started_s is None:
                                self._overtake_clear_started_s = (
                                    observation.timestamp_s
                                )
                            if (
                                observation.timestamp_s
                                - self._overtake_clear_started_s
                                >= self.config.complex_overtake_clear_hold_s
                            ):
                                self._overtake_return_started_s = (
                                    observation.timestamp_s
                                )
                        else:
                            self._overtake_clear_started_s = None
                    elif (
                        gap is None
                        and remaining_m <= self.config.overtake_merge_zone_m
                    ):
                        self._overtake_return_started_s = (
                            observation.timestamp_s
                        )
                return_elapsed_s = (
                    None
                    if self._overtake_return_started_s is None
                    else max(
                        0.0,
                        observation.timestamp_s
                        - self._overtake_return_started_s,
                    )
                )
                lateral_offset = self._overtake_offset(
                    elapsed_s,
                    remaining_m,
                    return_elapsed_s,
                    (
                        self._complex_overtake_lane_offset(
                            observation,
                            scene_name,
                        )
                    ),
                )
                if lateral_offset > 1e-6:
                    control_observation = replace(
                        observation,
                        route=offset_polyline(observation.route, lateral_offset),
                    )
                returning = return_elapsed_s is not None
                left_blinker_on = not returning and elapsed_s < 4.0
                right_blinker_on = returning and lateral_offset > 0.05
                target_speed = min(
                    target_speed,
                    self.config.overtake_speed_mps,
                )
                if (
                    gap is not None
                    and gap <= 5.0
                    and (
                        lateral is None
                        or abs(lateral)
                        <= self.config.overtake_lateral_tolerance_m
                    )
                ):
                    target_speed = min(
                        target_speed,
                        max(0.0, gap - 3.0) * 1.5,
                    )
        elif is_lane_change:
            right_blinker_on = (
                observation.timestamp_s
                <= self.config.lane_change_signal_duration_s
            )
        if is_intersection:
            turn_direction = self._required_turn_direction(
                observation,
                force_left=is_unprotected_left,
            )
            if is_unprotected_left or turn_direction == "left":
                left_blinker_on = True
            elif turn_direction == "right":
                right_blinker_on = True
            traffic_light = self._nearest_traffic_light(observation)
            if traffic_light is not None:
                light, distance_m = traffic_light
                light_state = getattr(
                    light,
                    f"{turn_direction}_state",
                ).upper()
                remaining_s = getattr(
                    light,
                    f"{turn_direction}_remaining_s",
                    0.0,
                )
                time_to_stop_line = distance_m / max(
                    observation.ego.speed_mps,
                    0.5,
                )
                green_will_end = (
                    light_state == "GREEN"
                    and remaining_s > 0.0
                    and distance_m
                    <= self.config.traffic_light_slowdown_m
                    and (
                        time_to_stop_line
                        + self.config.traffic_light_green_margin_s
                        >= remaining_s
                    )
                )
                if (
                    distance_m <= self.config.traffic_light_slowdown_m
                    and (
                        light_state in {"RED", "YELLOW"}
                        or green_will_end
                    )
                ):
                    braking_speed = sqrt(
                        2.0
                        * self.config.traffic_light_decel_mps2
                        * max(0.0, distance_m - self.config.traffic_light_stop_m)
                    )
                    target_speed = min(target_speed, braking_speed)
                    traffic_light_hold = (
                        distance_m <= self.config.traffic_light_stop_m
                    )
                    hold_for_intersection = (
                        hold_for_intersection or traffic_light_hold
                    )
            stop_sign_line = self._nearest_stop_sign_line(observation)
            if stop_sign_line is not None:
                stop_dx = stop_sign_line.x - observation.ego.pose.x
                stop_dy = stop_sign_line.y - observation.ego.pose.y
                stop_distance = sqrt(stop_dx * stop_dx + stop_dy * stop_dy)
                if stop_distance <= self.config.stop_sign_slowdown_m:
                    target_speed = min(
                        target_speed,
                        sqrt(
                            2.0
                            * self.config.stop_sign_decel_mps2
                            * max(
                                0.0,
                                stop_distance
                                - self.config.stop_sign_stop_m,
                            )
                        ),
                    )
                if (
                    stop_distance <= self.config.stop_sign_stop_m
                    and observation.ego.speed_mps <= 0.15
                ):
                    if self._active_stop_sign != stop_sign_line:
                        self._active_stop_sign = stop_sign_line
                        self._stop_sign_hold_started_s = (
                            observation.timestamp_s
                        )
                    hold_elapsed = (
                        observation.timestamp_s
                        - (
                            self._stop_sign_hold_started_s
                            if self._stop_sign_hold_started_s is not None
                            else observation.timestamp_s
                        )
                    )
                    if hold_elapsed >= self.config.stop_sign_hold_s:
                        self._handled_stop_signs.add(stop_sign_line)
                        self._active_stop_sign = None
                        self._stop_sign_hold_started_s = None
                        if not hold_for_intersection:
                            target_speed = self._scene_speed(scene_name)
                    else:
                        target_speed = 0.0
                        hold_for_intersection = True

        if "车辆停止" in scene_name or is_parking:
            stop_point = self._parking_stop_point(
                observation,
                observation.target_point,
            )
        else:
            stop_point = None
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
        elif is_lane_change:
            cross_track_gain = self.config.lane_change_cross_track_gain_per_m
        elif is_roundabout:
            cross_track_gain = self.config.roundabout_cross_track_gain_per_m
        elif is_overtake:
            cross_track_gain = self.config.overtake_cross_track_gain_per_m
        elif is_auxiliary_road:
            cross_track_gain = self.config.auxiliary_road_cross_track_gain_per_m
        elif is_parking:
            cross_track_gain = self.config.parking_cross_track_gain_per_m
        elif is_unprotected_left:
            cross_track_gain = (
                self.config.unprotected_left_cross_track_gain_per_m
            )
        elif is_t_junction:
            cross_track_gain = (
                self.config.t_junction_cross_track_gain_per_m
            )
        elif is_intersection:
            cross_track_gain = self.config.intersection_cross_track_gain_per_m
        else:
            cross_track_gain = None
        max_brake = self.config.emergency_max_brake if is_emergency_stop else None
        if is_ring_turn:
            max_brake = self.config.ring_max_brake
        elif is_ramp:
            max_brake = self.config.ramp_max_brake
        elif is_roundabout:
            max_brake = self.config.roundabout_max_brake
        elif is_auxiliary_road:
            max_brake = self.config.auxiliary_road_max_brake
        elif is_parking:
            max_brake = self.config.parking_max_brake
        elif is_intersection:
            max_brake = self.config.intersection_max_brake
        throttle_speed_gain = (
            self.config.ring_throttle_speed_gain_per_mps
            if is_ring_turn
            else (
                self.config.ramp_throttle_speed_gain_per_mps
                if is_ramp
                else (
                    self.config.overtake_throttle_speed_gain_per_mps
                    if is_overtake
                    else (
                        self.config.roundabout_throttle_speed_gain_per_mps
                        if is_roundabout
                        else None
                    )
                )
            )
        )
        max_throttle = (
            self.config.ring_max_throttle
            if is_ring_turn
            else (
                self.config.ramp_max_throttle
                if is_ramp
                else (
                    self.config.overtake_max_throttle
                    if is_overtake
                    else (
                        self.config.roundabout_max_throttle
                        if is_roundabout
                        else None
                    )
                )
            )
        )
        if is_slope_parking:
            throttle_speed_gain = (
                self.config.slope_parking_throttle_speed_gain_per_mps
            )
            max_throttle = self.config.slope_parking_max_throttle
        if is_ramp:
            curvature_lookahead = self.config.ramp_curvature_lookahead_m
        elif is_roundabout:
            curvature_lookahead = self.config.roundabout_curvature_lookahead_m
        elif is_auxiliary_road:
            curvature_lookahead = (
                self.config.auxiliary_road_curvature_lookahead_m
            )
        else:
            curvature_lookahead = None
        if is_slope_parking:
            curvature_lookahead = (
                self.config.slope_parking_curve_lookahead_m
            )

        if is_ring_turn:
            lateral_acceleration_limit = (
                self.config.ring_max_lateral_acceleration_mps2
            )
        elif is_ramp:
            lateral_acceleration_limit = (
                self.config.ramp_max_lateral_acceleration_mps2
            )
        elif is_roundabout:
            lateral_acceleration_limit = (
                self.config.roundabout_max_lateral_acceleration_mps2
            )
        elif is_auxiliary_road:
            lateral_acceleration_limit = (
                self.config.auxiliary_road_max_lateral_acceleration_mps2
            )
        elif is_unprotected_left:
            lateral_acceleration_limit = (
                self.config.unprotected_left_max_lateral_acceleration_mps2
            )
        elif is_t_junction:
            lateral_acceleration_limit = (
                self.config.t_junction_max_lateral_acceleration_mps2
            )
        elif is_intersection:
            lateral_acceleration_limit = (
                self.config.intersection_max_lateral_acceleration_mps2
            )
        else:
            lateral_acceleration_limit = None
        if is_slope_parking:
            lateral_acceleration_limit = (
                self.config.slope_parking_max_lateral_acceleration_mps2
            )

        if is_ring_turn:
            curve_throttle_limit = self.config.ring_curve_max_throttle
        elif is_ramp:
            curve_throttle_limit = self.config.ramp_curve_max_throttle
        elif is_roundabout:
            curve_throttle_limit = self.config.roundabout_curve_max_throttle
        elif is_auxiliary_road:
            curve_throttle_limit = (
                self.config.auxiliary_road_curve_max_throttle
            )
        elif is_overtake:
            curve_throttle_limit = self.config.overtake_curve_max_throttle
        elif is_t_junction:
            curve_throttle_limit = (
                self.config.t_junction_curve_max_throttle
            )
        elif is_intersection:
            curve_throttle_limit = (
                self.config.intersection_curve_max_throttle
            )
        else:
            curve_throttle_limit = None
        if is_slope_parking:
            curve_throttle_limit = (
                self.config.slope_parking_curve_max_throttle
            )

        if is_ring_turn:
            curve_lookahead = self.config.ring_curve_lookahead_m
        elif is_ramp:
            curve_lookahead = self.config.ramp_curve_lookahead_m
        elif is_roundabout:
            curve_lookahead = self.config.roundabout_curve_lookahead_m
        elif is_auxiliary_road:
            curve_lookahead = self.config.auxiliary_road_curve_lookahead_m
        elif is_t_junction:
            curve_lookahead = self.config.t_junction_curve_lookahead_m
        elif is_intersection:
            curve_lookahead = self.config.intersection_curve_lookahead_m
        else:
            curve_lookahead = None

        command = self.follower.step(
            control_observation,
            target_speed_mps=target_speed,
            stop_at_route_end=stop_at_route_end,
            stop_point=stop_point,
            cross_track_gain_per_m=cross_track_gain,
            max_brake=max_brake,
            throttle_speed_gain_per_mps=throttle_speed_gain,
            max_throttle=max_throttle,
            route_end_decel_mps2=(
                self.config.parking_route_end_decel_mps2
                if is_parking
                else None
            ),
            stop_distance_tolerance_m=(
                (
                    self.config.slope_parking_stop_tolerance_m
                    if is_slope_parking
                    else self.config.parking_stop_tolerance_m
                )
                if is_parking
                else None
            ),
            stop_speed_mps=(
                self.config.parking_stop_speed_mps
                if is_parking
                else None
            ),
            curvature_lookahead_m=curvature_lookahead,
            max_lateral_acceleration_mps2=lateral_acceleration_limit,
            curve_max_throttle=curve_throttle_limit,
            curve_lookahead_m=curve_lookahead,
        )
        if is_t_junction:
            command = replace(
                command,
                steering=_clamp(
                    command.steering,
                    -self.config.t_junction_max_steering,
                    self.config.t_junction_max_steering,
                ),
                throttle=min(
                    command.throttle,
                    self.config.t_junction_max_throttle,
                ),
            )
        elif is_crossroad:
            crossroad_throttle_limit = (
                self.config.traffic_light_launch_max_throttle
                if observation.ego.speed_mps
                < self.config.traffic_light_launch_release_speed_mps
                else self.config.crossroad_max_throttle
            )
            command = replace(
                command,
                throttle=min(
                    command.throttle,
                    crossroad_throttle_limit,
                ),
            )
        if is_overtake and returning:
            command = replace(
                command,
                throttle=min(
                    command.throttle,
                    self.config.overtake_return_max_throttle,
                ),
            )
        if is_roundabout or is_t_junction:
            absolute_steering = abs(command.steering)
            if (
                absolute_steering
                >= self.config.corner_steering_throttle_threshold
            ):
                self._corner_steering_throttle_active = True
            elif (
                absolute_steering
                <= self.config.corner_steering_release_threshold
            ):
                self._corner_steering_throttle_active = False
        else:
            self._corner_steering_throttle_active = False
        if self._corner_steering_throttle_active:
            corner_throttle_limit = (
                self.config.t_junction_corner_max_throttle
                if is_t_junction
                else self.config.corner_steering_max_throttle
            )
            command = replace(
                command,
                throttle=min(
                    command.throttle,
                    corner_throttle_limit,
                ),
            )
            if (
                is_t_junction
                and observation.ego.speed_mps
                < self.config.t_junction_creep_speed_mps
                and command.brake <= 0.01
                and command.throttle <= 0.01
            ):
                command = replace(
                    command,
                    throttle=self.config.t_junction_creep_throttle,
                )
        if traffic_light_hold and observation.ego.speed_mps <= 0.15:
            self._traffic_light_launch_throttle_active = True
        elif (
            self._traffic_light_launch_throttle_active
            and observation.ego.speed_mps
            >= self.config.traffic_light_launch_release_speed_mps
        ):
            self._traffic_light_launch_throttle_active = False
        if self._traffic_light_launch_throttle_active:
            command = replace(
                command,
                throttle=min(
                    command.throttle,
                    self.config.traffic_light_launch_max_throttle,
                ),
            )
        if hold_for_intersection:
            if observation.ego.speed_mps <= 0.15:
                command = replace(
                    command,
                    throttle=0.0,
                    brake=1.0,
                    gear="P",
                )
            else:
                command = replace(
                    command,
                    throttle=0.0,
                    brake=max(
                        command.brake,
                        self.config.intersection_hold_brake,
                    ),
                )
        return replace(
            command,
            left_blinker_on=left_blinker_on,
            right_blinker_on=right_blinker_on,
        )

    @staticmethod
    def _nearest_traffic_light(
        observation: Observation,
    ) -> tuple[TrafficLightObservation, float] | None:
        pose = observation.ego.pose
        candidates: list[tuple[TrafficLightObservation, float]] = []
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        for light in observation.traffic_lights:
            reference = light.stop_line or light.position
            dx = reference.x - pose.x
            dy = reference.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            lateral = -sin_heading * dx + cos_heading * dy
            if longitudinal < -2.0 or abs(lateral) > 12.0:
                continue
            candidates.append((light, max(0.0, longitudinal)))
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate[1])

    def _route_to_target(
        self,
        route: tuple[Vec2, ...],
        target: Vec2,
        position: Vec2,
    ) -> tuple[Vec2, ...]:
        if (
            position.distance_to(target)
            <= self.config.parking_terminal_approach_m
        ):
            dx = target.x - position.x
            dy = target.y - position.y
            distance = sqrt(dx * dx + dy * dy)
            if distance > 1e-6:
                preview_distance = self.follower.config.lookahead_min_m
                preview = Vec2(
                    target.x + dx / distance * preview_distance,
                    target.y + dy / distance * preview_distance,
                )
                return (position, target, preview)
            return (position, target)
        if not route:
            return (target,)
        if route[-1].distance_to(target) <= 1e-6:
            return route
        return (*route, target)

    def _parking_avoidance_route(
        self,
        observation: Observation,
        route: tuple[Vec2, ...],
        target: Vec2,
    ) -> tuple[Vec2, ...] | None:
        if len(route) < 2:
            return route
        pose = observation.ego.pose
        ego_projection = project_point_to_polyline(
            pose.position,
            route,
            start_index=max(0, self.follower._route_progress_index - 3),
            end_index=min(
                len(route) - 1,
                self.follower._route_progress_index + 80,
            ),
        )
        if ego_projection is None:
            return route

        raw_path = [pose.position]
        raw_path.extend(route[ego_projection.segment_index + 1 :])
        if raw_path[-1].distance_to(target) > 1e-6:
            raw_path.append(target)
        else:
            raw_path[-1] = target
        path = self._densify_path(
            tuple(raw_path),
            self.config.parking_path_spacing_m,
        )
        if not self._parking_path_collides(path, observation):
            return route
        if self._parking_avoidance_offset_m is not None:
            cached = self._offset_dense_path(
                path,
                self._parking_avoidance_offset_m,
            )
            if not self._parking_path_collides(cached, observation):
                return tuple(cached)

        max_offset = self.config.parking_avoidance_max_offset_m
        step = max(self.config.parking_avoidance_step_m, 1e-6)
        offset_m = step
        while offset_m <= max_offset + 1e-9:
            for direction in (1.0, -1.0):
                candidate = self._offset_dense_path(
                    path,
                    direction * offset_m,
                )
                if not self._parking_path_collides(
                    candidate,
                    observation,
                ):
                    self._parking_avoidance_offset_m = (
                        direction * offset_m
                    )
                    return tuple(candidate)
            offset_m += step
        return None

    def _offset_dense_path(
        self,
        path: list[Vec2],
        lateral_offset_m: float,
    ) -> list[Vec2]:
        cumulative = [0.0]
        for start, end in zip(path, path[1:]):
            cumulative.append(
                cumulative[-1] + start.distance_to(end)
            )
        total_distance = cumulative[-1]
        shifted: list[Vec2] = []
        for index, point in enumerate(path):
            if index == 0 or index == len(path) - 1:
                shifted.append(point)
                continue
            previous = path[index - 1]
            following = path[index + 1]
            dx = following.x - previous.x
            dy = following.y - previous.y
            tangent_length = sqrt(dx * dx + dy * dy)
            if tangent_length <= 1e-9:
                shifted.append(point)
                continue
            remaining = total_distance - cumulative[index]
            scale = min(
                1.0,
                cumulative[index]
                / max(self.config.parking_avoidance_taper_in_m, 1e-6),
                remaining
                / max(self.config.parking_avoidance_taper_out_m, 1e-6),
            )
            lateral_offset = lateral_offset_m * max(0.0, scale)
            shifted.append(
                Vec2(
                    x=point.x - lateral_offset * dy / tangent_length,
                    y=point.y + lateral_offset * dx / tangent_length,
                )
            )
        return shifted

    def _parking_path_collides(
        self,
        path: list[Vec2],
        observation: Observation,
    ) -> bool:
        ego_length = observation.ego.length_m or 4.0
        ego_width = (
            observation.ego.width_m
            or self.config.parking_default_ego_width_m
        )
        obstacle_rectangles = []
        for obstacle in observation.obstacles:
            if (
                obstacle.kind.upper() in _NON_PHYSICAL_OBSTACLE_KINDS
                or obstacle.length_m <= 0.0
                or obstacle.width_m <= 0.0
            ):
                continue
            obstacle_rectangles.append(
                self._rectangle_corners(
                    obstacle.position,
                    obstacle.heading_rad,
                    obstacle.length_m,
                    obstacle.width_m,
                )
            )
        if not obstacle_rectangles:
            return False
        for index, point in enumerate(path):
            if index == 0:
                heading = atan2(
                    path[1].y - point.y,
                    path[1].x - point.x,
                )
            elif index == len(path) - 1:
                heading = atan2(
                    point.y - path[index - 1].y,
                    point.x - path[index - 1].x,
                )
            else:
                heading = atan2(
                    path[index + 1].y - path[index - 1].y,
                    path[index + 1].x - path[index - 1].x,
                )
            ego_rectangle = self._rectangle_corners(
                point,
                heading,
                ego_length,
                ego_width,
            )
            if any(
                self._rectangles_overlap(ego_rectangle, obstacle)
                for obstacle in obstacle_rectangles
            ):
                return True
        return False

    @staticmethod
    def _rectangle_corners(
        center: Vec2,
        heading: float,
        length: float,
        width: float,
    ) -> tuple[Vec2, ...]:
        forward = Vec2(cos(heading), sin(heading))
        left = Vec2(-forward.y, forward.x)
        return tuple(
            Vec2(
                center.x
                + forward.x * longitudinal
                + left.x * lateral,
                center.y
                + forward.y * longitudinal
                + left.y * lateral,
            )
            for longitudinal, lateral in (
                (length / 2.0, width / 2.0),
                (length / 2.0, -width / 2.0),
                (-length / 2.0, -width / 2.0),
                (-length / 2.0, width / 2.0),
            )
        )

    @staticmethod
    def _rectangles_overlap(
        first: tuple[Vec2, ...],
        second: tuple[Vec2, ...],
    ) -> bool:
        for polygon in (first, second):
            for index in range(4):
                start = polygon[index]
                end = polygon[(index + 1) % 4]
                axis = Vec2(-(end.y - start.y), end.x - start.x)
                first_projection = [
                    axis.x * point.x + axis.y * point.y
                    for point in first
                ]
                second_projection = [
                    axis.x * point.x + axis.y * point.y
                    for point in second
                ]
                if (
                    max(first_projection) < min(second_projection)
                    or max(second_projection) < min(first_projection)
                ):
                    return False
        return True

    @staticmethod
    def _densify_path(
        path: tuple[Vec2, ...],
        spacing_m: float,
    ) -> list[Vec2]:
        if len(path) < 2 or spacing_m <= 0.0:
            return list(path)
        dense = [path[0]]
        for start, end in zip(path, path[1:]):
            segment_length = start.distance_to(end)
            divisions = max(1, int(segment_length / spacing_m + 0.999999))
            for index in range(1, divisions + 1):
                fraction = index / divisions
                dense.append(
                    Vec2(
                        x=start.x + (end.x - start.x) * fraction,
                        y=start.y + (end.y - start.y) * fraction,
                    )
                )
        return dense

    def _parking_stop_point(
        self,
        observation: Observation,
        target: Vec2 | None,
    ) -> Vec2 | None:
        if target is None or "上下坡驻车" not in str(
            observation.metadata.get("scene_name", "")
        ):
            return target
        pose = observation.ego.pose
        dx = target.x - pose.x
        dy = target.y - pose.y
        distance = sqrt(dx * dx + dy * dy)
        if distance <= 1e-6:
            return target
        compensation = self.config.slope_parking_stop_compensation_m
        return Vec2(
            target.x + dx / distance * compensation,
            target.y + dy / distance * compensation,
        )

    def _nearest_stop_sign_line(
        self,
        observation: Observation,
    ) -> Vec2 | None:
        pose = observation.ego.pose
        candidates: list[tuple[Vec2, float]] = []
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        for point in observation.stop_sign_lines:
            if point in self._handled_stop_signs:
                continue
            dx = point.x - pose.x
            dy = point.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            lateral = -sin_heading * dx + cos_heading * dy
            if longitudinal < -2.0 or abs(lateral) > 6.0:
                continue
            candidates.append((point, sqrt(dx * dx + dy * dy)))
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate[1])[0]

    def _required_turn_direction(
        self,
        observation: Observation,
        *,
        force_left: bool,
    ) -> str:
        if force_left:
            return "left"
        projection = project_point_to_polyline(
            observation.ego.pose.position,
            observation.route,
            start_index=max(0, self.follower._route_progress_index - 3),
            end_index=min(
                len(observation.route) - 1,
                self.follower._route_progress_index + 30,
            ),
        )
        target = point_at_lookahead(
            observation.route,
            observation.ego.pose.position,
            10.0,
            projection=projection,
        )
        if target is None:
            return "straight"
        heading_error = normalize_angle(
            bearing_to_target(observation.ego.pose, target)
        )
        if heading_error > 0.35:
            return "left"
        if heading_error < -0.35:
            return "right"
        return "straight"

    def _update_overtake_state(
        self,
        observation: Observation,
        *,
        trigger_gap_m: float,
    ) -> None:
        if self._overtake_active:
            return
        gap = observation.forward_obstacle_center_distance_m
        lateral = observation.forward_obstacle_lateral_m
        same_lane = (
            lateral is not None
            and abs(lateral) <= self.config.overtake_lateral_tolerance_m
        )
        if gap is not None and gap <= trigger_gap_m and (
            lateral is None or same_lane
        ):
            self._overtake_active = True
            self._overtake_started_s = observation.timestamp_s
        elif observation.timestamp_s >= 3.0:
            self._overtake_active = True
            self._overtake_started_s = observation.timestamp_s

    def _overtake_offset(
        self,
        elapsed_s: float,
        remaining_m: float,
        return_elapsed_s: float | None,
        lane_offset: float,
    ) -> float:
        offset = min(
            lane_offset,
            elapsed_s * self.config.overtake_offset_rate_mps,
        )
        if return_elapsed_s is not None:
            return_duration = max(
                self.config.overtake_return_s,
                lane_offset
                / max(
                    self.config.overtake_return_lateral_rate_mps,
                    1e-6,
                ),
            )
            return_offset = (
                return_elapsed_s
                * lane_offset
                / max(return_duration, 1e-6)
            )
            offset = max(0.0, lane_offset - return_offset)
        if (
            return_elapsed_s is not None
            and remaining_m < self.config.overtake_merge_zone_m
        ):
            merge_fraction = _clamp(
                (remaining_m - 2.0)
                / max(self.config.overtake_merge_zone_m - 2.0, 1e-6),
                0.0,
                1.0,
            )
            offset = min(offset, lane_offset * merge_fraction)
        return _clamp(offset, 0.0, lane_offset)

    def _complex_overtake_lane_offset(
        self,
        observation: Observation,
        scene_name: str,
    ) -> float:
        base_offset = self.config.overtake_lane_offset_m
        if "复杂路况超车" not in scene_name:
            return base_offset
        gap = observation.forward_obstacle_center_distance_m
        lateral = observation.forward_obstacle_lateral_m
        if (
            self._overtake_extra_lane_started_s is None
            and gap is not None
            and gap <= self.config.complex_overtake_blocked_gap_m
            and (
                lateral is None
                or abs(lateral)
                <= self.config.overtake_lateral_tolerance_m
            )
        ):
            self._overtake_extra_lane_started_s = observation.timestamp_s
        if self._overtake_extra_lane_started_s is None:
            return base_offset
        extra_offset = min(
            self.config.complex_overtake_extra_lane_offset_m - base_offset,
            (
                observation.timestamp_s
                - self._overtake_extra_lane_started_s
            )
            * self.config.overtake_offset_rate_mps,
        )
        return base_offset + max(0.0, extra_offset)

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
        if "限速行驶" in normalized:
            return self.config.speed_limit_scene_speed_mps
        if "车辆变道" in normalized:
            return self.config.lane_change_speed_mps
        if "环岛" in normalized:
            return self.config.roundabout_speed_mps
        if "复杂路况超车" in normalized:
            return self.config.complex_overtake_speed_mps
        if "超车" in normalized:
            return self.config.overtake_speed_mps
        if "辅路" in normalized:
            return self.config.auxiliary_road_speed_mps
        if "驻车" in normalized or "泊车" in normalized:
            return self.config.parking_speed_mps
        if "丁字路口" in normalized:
            return self.config.t_junction_speed_mps
        if "十字路口" in normalized:
            return self.config.crossroad_speed_mps
        if "无保护左转" in normalized:
            return self.config.unprotected_left_speed_mps
        if "车辆直行" in normalized:
            return self.config.straight_speed_mps
        return self.follower.config.max_speed_mps
