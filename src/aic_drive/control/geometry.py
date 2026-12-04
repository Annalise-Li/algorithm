from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

from aic_drive.domain import Pose2D, Vec2


def normalize_angle(angle_rad: float) -> float:
    return (angle_rad + pi) % (2.0 * pi) - pi


def distance(first: Vec2, second: Vec2) -> float:
    return hypot(second.x - first.x, second.y - first.y)


def world_to_local(position: Vec2, origin: Pose2D) -> Vec2:
    dx = position.x - origin.x
    dy = position.y - origin.y
    cos_heading = cos(origin.heading_rad)
    sin_heading = sin(origin.heading_rad)
    return Vec2(
        x=cos_heading * dx + sin_heading * dy,
        y=-sin_heading * dx + cos_heading * dy,
    )


def local_to_world(position: Vec2, origin: Pose2D) -> Vec2:
    cos_heading = cos(origin.heading_rad)
    sin_heading = sin(origin.heading_rad)
    return Vec2(
        x=origin.x + cos_heading * position.x - sin_heading * position.y,
        y=origin.y + sin_heading * position.x + cos_heading * position.y,
    )


@dataclass(frozen=True)
class Projection:
    point: Vec2
    segment_index: int
    segment_fraction: float
    distance_m: float


def project_point_to_segment(
    point: Vec2,
    start: Vec2,
    end: Vec2,
    segment_index: int = 0,
) -> Projection:
    dx = end.x - start.x
    dy = end.y - start.y
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        fraction = 0.0
        projected = start
    else:
        fraction = (
            (point.x - start.x) * dx + (point.y - start.y) * dy
        ) / length_sq
        fraction = max(0.0, min(1.0, fraction))
        projected = Vec2(start.x + fraction * dx, start.y + fraction * dy)
    return Projection(
        point=projected,
        segment_index=segment_index,
        segment_fraction=fraction,
        distance_m=distance(point, projected),
    )


def project_point_to_polyline(
    point: Vec2,
    path: tuple[Vec2, ...],
    *,
    start_index: int = 0,
    end_index: int | None = None,
) -> Projection | None:
    if not path:
        return None
    if len(path) == 1:
        return Projection(
            point=path[0],
            segment_index=0,
            segment_fraction=0.0,
            distance_m=distance(point, path[0]),
        )

    last_segment_index = len(path) - 2
    first_segment_index = max(0, min(start_index, last_segment_index))
    final_segment_index = (
        last_segment_index
        if end_index is None
        else max(first_segment_index, min(end_index, last_segment_index))
    )

    best: Projection | None = None
    for index in range(first_segment_index, final_segment_index + 1):
        start = path[index]
        end = path[index + 1]
        candidate = project_point_to_segment(point, start, end, index)
        if best is None or candidate.distance_m < best.distance_m:
            best = candidate
    return best


def point_at_lookahead(
    path: tuple[Vec2, ...],
    origin: Vec2,
    lookahead_m: float,
    *,
    projection: Projection | None = None,
) -> Vec2 | None:
    if projection is None:
        projection = project_point_to_polyline(origin, path)
    if projection is None:
        return None
    if len(path) == 1 or lookahead_m <= 0.0:
        return projection.point

    remaining = lookahead_m
    for index in range(projection.segment_index, len(path) - 1):
        start = path[index]
        end = path[index + 1]
        fraction = projection.segment_fraction if index == projection.segment_index else 0.0
        segment_length = distance(start, end)
        available = segment_length * (1.0 - fraction)
        if available >= remaining and segment_length > 1e-9:
            next_fraction = fraction + remaining / segment_length
            return Vec2(
                x=start.x + next_fraction * (end.x - start.x),
                y=start.y + next_fraction * (end.y - start.y),
            )
        remaining -= available

    return path[-1]


def path_remaining_distance(
    path: tuple[Vec2, ...],
    origin: Vec2,
    *,
    projection: Projection | None = None,
) -> float:
    if projection is None:
        projection = project_point_to_polyline(origin, path)
    if projection is None:
        return 0.0
    if len(path) < 2:
        return distance(origin, projection.point)

    remaining = distance(projection.point, path[projection.segment_index + 1])
    for start, end in zip(
        path[projection.segment_index + 1 :],
        path[projection.segment_index + 2 :],
    ):
        remaining += distance(start, end)
    return remaining


def signed_cross_track_distance(
    path: tuple[Vec2, ...],
    origin: Vec2,
    *,
    projection: Projection | None = None,
) -> float | None:
    if projection is None:
        projection = project_point_to_polyline(origin, path)
    if projection is None:
        return None
    if len(path) < 2:
        return distance(origin, projection.point)

    start = path[projection.segment_index]
    end = path[projection.segment_index + 1]
    segment_length = distance(start, end)
    if segment_length <= 1e-9:
        return 0.0
    cross = (
        (end.x - start.x) * (origin.y - start.y)
        - (end.y - start.y) * (origin.x - start.x)
    )
    return cross / segment_length


def offset_polyline(
    path: tuple[Vec2, ...],
    lateral_m: float,
) -> tuple[Vec2, ...]:
    if len(path) < 2 or abs(lateral_m) <= 1e-9:
        return path

    offset_points: list[Vec2] = []
    for index, point in enumerate(path):
        if index == 0:
            previous_point, next_point = point, path[1]
        elif index == len(path) - 1:
            previous_point, next_point = path[index - 1], point
        else:
            previous_point = path[index - 1]
            next_point = path[index + 1]
        dx = next_point.x - previous_point.x
        dy = next_point.y - previous_point.y
        length = hypot(dx, dy)
        if length <= 1e-9:
            offset_points.append(point)
            continue
        offset_points.append(
            Vec2(
                x=point.x - lateral_m * dy / length,
                y=point.y + lateral_m * dx / length,
            )
        )
    return tuple(offset_points)


def max_curvature_ahead(
    path: tuple[Vec2, ...],
    origin: Vec2,
    horizon_m: float,
    *,
    projection: Projection | None = None,
) -> float:
    if projection is None:
        projection = project_point_to_polyline(origin, path)
    if projection is None or len(path) < 3:
        return 0.0

    max_curvature = 0.0
    travelled = 0.0
    start_index = projection.segment_index
    for index in range(max(1, start_index), len(path) - 2):
        first = path[index - 1]
        middle = path[index]
        last = path[index + 1]
        first_length = distance(first, middle)
        second_length = distance(middle, last)
        third_length = distance(first, last)
        denominator = first_length * second_length * third_length
        if denominator <= 1e-9:
            continue
        twice_area = abs(
            (middle.x - first.x) * (last.y - first.y)
            - (middle.y - first.y) * (last.x - first.x)
        )
        max_curvature = max(max_curvature, 2.0 * twice_area / denominator)
        travelled += first_length
        if travelled > horizon_m:
            break
    return max_curvature


def bearing_to_target(origin: Pose2D, target: Vec2) -> float:
    local = world_to_local(target, origin)
    return atan2(local.y, local.x)

