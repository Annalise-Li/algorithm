import unittest
from math import pi

from aic_drive.control.geometry import (
    normalize_angle,
    offset_polyline,
    path_remaining_distance,
    point_at_lookahead,
    project_point_to_polyline,
    signed_cross_track_distance,
    world_to_local,
)
from aic_drive.domain import Pose2D, Vec2


class GeometryTests(unittest.TestCase):
    def test_offset_polyline_uses_left_positive_normal(self):
        path = (Vec2(0.0, 0.0), Vec2(10.0, 0.0))

        left = offset_polyline(path, 2.0)
        right = offset_polyline(path, -2.0)

        self.assertAlmostEqual(left[0].y, 2.0)
        self.assertAlmostEqual(left[1].y, 2.0)
        self.assertAlmostEqual(right[0].y, -2.0)
        self.assertAlmostEqual(right[1].y, -2.0)

    def test_normalize_angle(self):
        self.assertAlmostEqual(normalize_angle(3.0 * pi), -pi)
        self.assertAlmostEqual(normalize_angle(1.5 * pi), -0.5 * pi)

    def test_world_to_local_for_rotated_pose(self):
        pose = Pose2D(x=10.0, y=20.0, heading_rad=pi / 2.0)
        local = world_to_local(Vec2(10.0, 25.0), pose)
        self.assertAlmostEqual(local.x, 5.0)
        self.assertAlmostEqual(local.y, 0.0)

    def test_projection_to_polyline(self):
        path = (Vec2(0.0, 0.0), Vec2(10.0, 0.0), Vec2(10.0, 10.0))
        projection = project_point_to_polyline(Vec2(7.0, 2.0), path)
        self.assertIsNotNone(projection)
        self.assertEqual(projection.segment_index, 0)
        self.assertAlmostEqual(projection.point.x, 7.0)
        self.assertAlmostEqual(projection.distance_m, 2.0)

    def test_projection_can_be_limited_to_current_route_window(self):
        path = (
            Vec2(0.0, 0.0),
            Vec2(10.0, 0.0),
            Vec2(10.0, 10.0),
            Vec2(0.0, 10.0),
            Vec2(0.0, 0.5),
        )

        global_projection = project_point_to_polyline(Vec2(0.0, 0.5), path)
        bounded_projection = project_point_to_polyline(
            Vec2(0.0, 0.5),
            path,
            start_index=0,
            end_index=0,
        )

        self.assertEqual(global_projection.segment_index, 3)
        self.assertEqual(bounded_projection.segment_index, 0)

    def test_lookahead_across_segment_boundary(self):
        path = (Vec2(0.0, 0.0), Vec2(10.0, 0.0), Vec2(10.0, 10.0))
        target = point_at_lookahead(path, Vec2(8.0, 0.0), 4.0)
        self.assertIsNotNone(target)
        self.assertAlmostEqual(target.x, 10.0)
        self.assertAlmostEqual(target.y, 2.0)

    def test_path_remaining_distance(self):
        path = (Vec2(0.0, 0.0), Vec2(10.0, 0.0), Vec2(10.0, 10.0))
        remaining = path_remaining_distance(path, Vec2(7.0, 0.0))
        self.assertAlmostEqual(remaining, 13.0)

    def test_signed_cross_track_distance_uses_path_direction(self):
        path = (Vec2(0.0, 0.0), Vec2(10.0, 0.0))
        self.assertAlmostEqual(
            signed_cross_track_distance(path, Vec2(5.0, 1.5)),
            1.5,
        )
        self.assertAlmostEqual(
            signed_cross_track_distance(path, Vec2(5.0, -1.5)),
            -1.5,
        )


if __name__ == "__main__":
    unittest.main()

