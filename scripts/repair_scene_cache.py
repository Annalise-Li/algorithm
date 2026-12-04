from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def default_scene_root() -> Path:
    app_data = os.environ.get("APPDATA")
    if not app_data:
        raise RuntimeError("APPDATA is not set")
    return (
        Path(app_data)
        / "com.i-mylab.metapower-desktop"
        / "car"
        / "scenes"
    )


def repair_json_file(path: Path) -> str:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    try:
        json.loads(text)
        return "ok"
    except json.JSONDecodeError as error:
        if not isinstance(error, json.JSONDecodeError):
            raise

    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip())
    if not isinstance(value, list):
        raise ValueError(f"{path} does not contain a JSON list")

    cleaned = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    path.write_text(cleaned, encoding="utf-8")
    return f"repaired ({len(raw)} -> {len(cleaned.encode('utf-8'))} bytes)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair concatenated MetaCar JSON caches.")
    parser.add_argument(
        "--root",
        type=Path,
        default=default_scene_root(),
        help="Downloaded scene root directory.",
    )
    args = parser.parse_args()

    route_files = sorted(
        args.root.glob("*/SmartCar_Data/StreamingAssets/mapfile/route")
    )
    if not route_files:
        print(f"No route files found under {args.root}")
        return 1

    for route_file in route_files:
        scene_name = route_file.parents[3].name
        print(f"{scene_name}: {repair_json_file(route_file)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
