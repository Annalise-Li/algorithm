from __future__ import annotations

import argparse
import json
from pathlib import Path

from aic_drive.adapters.mock import MockBicycleAdapter
from aic_drive.control.pure_pursuit import PurePursuitConfig, PurePursuitController
from aic_drive.control.safety import SafetyConfig, SafetySupervisor
from aic_drive.runtime.loop import run_episode
from aic_drive.runtime.recording import RunRecorder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the offline AIC drive demo.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Maximum number of simulation steps.",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=None,
        help="Optional directory used to store a replayable run.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    adapter = MockBicycleAdapter()
    controller = PurePursuitController(PurePursuitConfig())
    safety = SafetySupervisor(SafetyConfig())

    recorder = RunRecorder(args.record_dir) if args.record_dir else None
    try:
        summary = run_episode(
            adapter=adapter,
            algorithm=controller,
            safety=safety,
            recorder=recorder,
            max_steps=args.max_steps,
        )
    finally:
        adapter.close()
        if recorder is not None:
            recorder.close()

    print(
        json.dumps(
            {
                **summary.to_dict(),
                "run_dir": str(recorder.run_dir) if recorder else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary.done else 1


if __name__ == "__main__":
    raise SystemExit(main())

