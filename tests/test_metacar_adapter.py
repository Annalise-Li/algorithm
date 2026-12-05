import unittest
from importlib.util import find_spec
from math import radians
from types import SimpleNamespace

from aic_drive.adapters.metacar import MetacarAdapter, _build_vehicle_control
from aic_drive.domain import ControlCommand


def _message(
    *,
    used_time=1.0,
    x=0.0,
    y=0.0,
    heading_degrees=0.0,
    speed=2.0,
    obstacles=(),
    end_point=None,
    traffic_light_groups=(),
):
    return SimpleNamespace(
        trajectory=[SimpleNamespace(x=0.0, y=0.0), SimpleNamespace(x=20.0, y=0.0)],
        pose_gnss=SimpleNamespace(
            pos_x=x,
            pos_y=y,
            ori_z=heading_degrees,
        ),
        main_vehicle=SimpleNamespace(
            speed=speed,
            length=4.0,
            width=2.0,
            gear=SimpleNamespace(name="DRIVE"),
        ),
        obstacles=list(obstacles),
        traffic_light_groups=list(traffic_light_groups),
        scene_status=SimpleNamespace(
            sub_scene_name="车辆直行",
            used_time=used_time,
            time_limit=120.0,
            end_point=end_point,
        ),
    )


class FakeSceneAPI:
    def __init__(self, messages, roads=()):
        self._messages = messages
        self._roads = list(roads)
        self.connect_calls = 0
        self.controls = []

    def connect(self):
        self.connect_calls += 1

    def get_scene_static_data(self):
        return SimpleNamespace(
            route=[SimpleNamespace(x=0.0, y=0.0), SimpleNamespace(x=30.0, y=0.0)],
            roads=self._roads,
        )

    def main_loop(self):
        for message in self._messages:
            yield message, []

    def set_vehicle_control(self, control):
        self.controls.append(control)


class DisconnectingSceneAPI(FakeSceneAPI):
    def main_loop(self):
        yield self._messages[0], []
        raise ConnectionResetError("scene disconnected")


class MetacarAdapterTests(unittest.TestCase):
    def test_reset_maps_pose_route_and_obstacle_clearance(self):
        obstacle = SimpleNamespace(
            pos_x=10.0,
            pos_y=0.0,
            length=2.0,
        )
        api = FakeSceneAPI([_message(obstacles=[obstacle])])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertEqual(api.connect_calls, 1)
        self.assertAlmostEqual(observation.ego.pose.x, 0.0)
        self.assertAlmostEqual(observation.ego.speed_mps, 2.0)
        self.assertAlmostEqual(observation.ego.length_m, 4.0)
        self.assertAlmostEqual(observation.ego.width_m, 2.0)
        self.assertEqual(observation.route[-1].x, 30.0)
        self.assertAlmostEqual(observation.nearest_obstacle_distance_m, 7.0)
        self.assertAlmostEqual(observation.forward_obstacle_center_distance_m, 10.0)
        self.assertAlmostEqual(observation.forward_obstacle_lateral_m, 0.0)
        self.assertEqual(observation.metadata["scene_name"], "车辆直行")

    def test_step_sends_control_and_finishes_when_scene_closes(self):
        api = FakeSceneAPI([_message(), _message(used_time=1.1, speed=3.0)])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)
        adapter.reset()

        result = adapter.step(ControlCommand(throttle=0.3, steering=0.1))
        final_result = adapter.step(ControlCommand())

        self.assertEqual(
            api.controls,
            [ControlCommand(throttle=0.3, steering=0.1), ControlCommand()],
        )
        self.assertFalse(result.done)
        self.assertAlmostEqual(
            result.observation.ego.acceleration_mps2,
            10.0,
        )
        self.assertTrue(final_result.done)
        self.assertEqual(final_result.info["reason"], "scene_finished")

    def test_close_sends_parking_control_while_scene_is_active(self):
        api = FakeSceneAPI([_message()])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)
        adapter.reset()

        adapter.close()

        self.assertEqual(len(api.controls), 1)
        self.assertEqual(api.controls[0].gear, "P")
        self.assertEqual(api.controls[0].brake, 1.0)

    def test_close_sends_parking_control_after_scene_finishes(self):
        api = FakeSceneAPI([_message()])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)
        adapter.reset()
        adapter.step(ControlCommand())

        adapter.close()

        self.assertEqual(api.controls[-1].gear, "P")
        self.assertEqual(api.controls[-1].brake, 1.0)

    def test_heading_is_converted_from_degrees_to_radians(self):
        api = FakeSceneAPI([_message(heading_degrees=90.0)])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertAlmostEqual(observation.ego.pose.heading_rad, -radians(90.0))

    def test_forward_obstacle_lateral_offset_is_exposed(self):
        obstacle = SimpleNamespace(
            pos_x=10.0,
            pos_y=1.0,
            length=2.0,
        )
        api = FakeSceneAPI([_message(obstacles=[obstacle])])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertAlmostEqual(observation.forward_obstacle_lateral_m, 1.0)

    def test_traffic_light_states_are_exposed(self):
        light = SimpleNamespace(
            road_id="road-1",
            position=SimpleNamespace(x=20.0, y=0.0),
            straight_state=SimpleNamespace(name="RED"),
            left_state=SimpleNamespace(name="GREEN"),
            right_state=SimpleNamespace(name="YELLOW"),
            straight_remaining_time=8.0,
            left_remaining_time=12.0,
            right_remaining_time=2.0,
        )
        group = SimpleNamespace(traffic_lights=[light])
        api = FakeSceneAPI(
            [_message(traffic_light_groups=[group])]
        )
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertEqual(len(observation.traffic_lights), 1)
        self.assertEqual(observation.traffic_lights[0].straight_state, "RED")
        self.assertEqual(observation.traffic_lights[0].left_state, "GREEN")

    def test_traffic_light_uses_matching_road_stop_line(self):
        light = SimpleNamespace(
            road_id="road-2",
            position=SimpleNamespace(x=20.0, y=0.0),
            straight_state=SimpleNamespace(name="GREEN"),
            left_state=SimpleNamespace(name="RED"),
            right_state=SimpleNamespace(name="RED"),
            straight_remaining_time=8.0,
            left_remaining_time=0.0,
            right_remaining_time=0.0,
        )
        group = SimpleNamespace(traffic_lights=[light])
        roads = [
            SimpleNamespace(
                id="road-1",
                traffic_sign_type=SimpleNamespace(name="NO_SIGN"),
                stop_line=[SimpleNamespace(x=10.0, y=0.0)],
            ),
            SimpleNamespace(
                id="road-2",
                traffic_sign_type=SimpleNamespace(name="NO_SIGN"),
                stop_line=[
                    SimpleNamespace(x=18.0, y=2.0),
                    SimpleNamespace(x=18.0, y=-2.0),
                ],
            ),
        ]
        api = FakeSceneAPI(
            [_message(traffic_light_groups=[group])],
            roads=roads,
        )
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        stop_line = observation.traffic_lights[0].stop_line
        self.assertIsNotNone(stop_line)
        self.assertAlmostEqual(stop_line.x, 18.0)
        self.assertAlmostEqual(stop_line.y, 0.0)

    def test_structured_obstacle_observation_is_exposed(self):
        obstacle = SimpleNamespace(
            id=7,
            type=SimpleNamespace(name="PEDESTRIAN"),
            pos_x=10.0,
            pos_y=1.0,
            ori_z=90.0,
            length=1.0,
            width=0.8,
            vel_x=0.5,
            vel_y=0.0,
            extra_info="crossing",
        )
        api = FakeSceneAPI([_message(obstacles=[obstacle])])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertEqual(len(observation.obstacles), 1)
        mapped = observation.obstacles[0]
        self.assertEqual(mapped.id, 7)
        self.assertEqual(mapped.kind, "PEDESTRIAN")
        self.assertAlmostEqual(mapped.heading_rad, -radians(90.0))
        self.assertAlmostEqual(mapped.velocity_mps.x, 0.5)
        self.assertAlmostEqual(mapped.speed_mps, 0.5)
        self.assertEqual(mapped.extra_info, "crossing")

    def test_parking_slot_is_not_treated_as_collision_obstacle(self):
        parking_slot = SimpleNamespace(
            id=-1,
            type=SimpleNamespace(name="PARKING_SLOT"),
            pos_x=6.0,
            pos_y=0.0,
            ori_z=0.0,
            length=5.5,
            width=2.5,
            vel_x=0.0,
            vel_y=0.0,
            extra_info=None,
        )
        api = FakeSceneAPI([_message(obstacles=[parking_slot])])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertIsNone(observation.nearest_obstacle_distance_m)
        self.assertIsNone(observation.forward_obstacle_center_distance_m)
        self.assertEqual(len(observation.obstacles), 1)
        self.assertEqual(observation.obstacles[0].kind, "PARKING_SLOT")

    def test_stop_sign_stop_lines_are_exposed(self):
        road = SimpleNamespace(
            traffic_sign_type=SimpleNamespace(name="STOP_SIGN"),
            stop_line=[SimpleNamespace(x=12.0, y=3.0)],
        )
        api = FakeSceneAPI([_message()], roads=[road])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertEqual(len(observation.stop_sign_lines), 1)
        self.assertAlmostEqual(observation.stop_sign_lines[0].x, 12.0)
        self.assertAlmostEqual(observation.stop_sign_lines[0].y, 3.0)

    def test_scene_end_point_is_mapped_to_target_point(self):
        api = FakeSceneAPI(
            [
                _message(
                    end_point=SimpleNamespace(
                        x=2.0,
                        y=3.0,
                        z=0.0,
                    )
                )
            ]
        )
        adapter = MetacarAdapter(api, control_builder=lambda command: command)

        observation = adapter.reset()

        self.assertEqual(observation.target_point.x, 2.0)
        self.assertEqual(observation.target_point.y, 3.0)

    @unittest.skipUnless(find_spec("metacar"), "MetaCar SDK is not installed")
    def test_internal_left_steering_is_inverted_for_official_control(self):
        control = _build_vehicle_control(ControlCommand(steering=0.4))
        self.assertAlmostEqual(control.steering, -0.4)

    @unittest.skipUnless(find_spec("metacar"), "MetaCar SDK is not installed")
    def test_turn_signals_are_forwarded_to_official_control(self):
        control = _build_vehicle_control(
            ControlCommand(left_blinker_on=True, right_blinker_on=False)
        )
        self.assertTrue(control.left_blinker_on)
        self.assertFalse(control.right_blinker_on)

    def test_step_treats_connection_reset_as_finished(self):
        api = DisconnectingSceneAPI([_message()])
        adapter = MetacarAdapter(api, control_builder=lambda command: command)
        adapter.reset()

        result = adapter.step(ControlCommand())

        self.assertTrue(result.done)
        self.assertEqual(result.info["reason"], "scene_finished")


if __name__ == "__main__":
    unittest.main()
