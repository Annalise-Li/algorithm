from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
from metacar import GearMode, SceneAPI, VehicleControl


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path("artifacts/official_probe")
    output_dir.mkdir(parents=True, exist_ok=True)

    api = SceneAPI()
    print("Waiting for the scene to connect to 127.0.0.1:5061/5063 ...")
    api.connect()

    static_data = api.get_scene_static_data()
    (output_dir / "scene_static_data.json").write_text(
        static_data.model_dump_json(by_alias=True, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "route_points": len(static_data.route),
                "roads": len(static_data.roads),
                "sub_scenes": len(static_data.sub_scenes),
                "is_vla": static_data.vla_extension is not None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    control = VehicleControl(brake=1.0, gear=GearMode.PARKING)
    for index, (sim_car_msg, frames) in enumerate(api.main_loop()):
        (output_dir / f"sim_car_msg_{index:03d}.json").write_text(
            sim_car_msg.model_dump_json(by_alias=True, indent=2),
            encoding="utf-8",
        )
        for camera_frame in frames:
            print(
                json.dumps(
                    {
                        "camera": camera_frame.id,
                        "shape": list(camera_frame.frame.shape),
                        "dtype": str(camera_frame.frame.dtype),
                    }
                )
            )
            cv2.imwrite(
                str(output_dir / f"camera_{camera_frame.id}_{index:03d}.png"),
                camera_frame.frame,
            )
        print(
            json.dumps(
                {
                    "frame": index,
                    "sub_scene": sim_car_msg.scene_status.sub_scene_name,
                    "used_time": sim_car_msg.scene_status.used_time,
                    "time_limit": sim_car_msg.scene_status.time_limit,
                    "speed": sim_car_msg.main_vehicle.speed,
                    "pose": sim_car_msg.pose_gnss.model_dump(by_alias=True),
                    "obstacles": len(sim_car_msg.obstacles),
                    "traffic_light_groups": len(sim_car_msg.traffic_light_groups),
                    "cameras": [frame.id for frame in frames],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        api.set_vehicle_control(control)
        if index >= 2:
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
