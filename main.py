#!/usr/bin/env python3
"""Doctor Strange AR — entry point."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Real-time Doctor Strange AR effects via webcam (MediaPipe Hands + Cairo/OpenGL)."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index (default 0). On Mac, Continuity Camera may be another index.",
    )
    parser.add_argument(
        "--smoke-test",
        type=int,
        metavar="N",
        default=0,
        help="Process N frames through all effects then exit (no interactive loop).",
    )
    args = parser.parse_args(argv)

    if args.smoke_test > 0:
        from doctor_strange_ar.app import smoke_test

        return smoke_test(camera_index=args.camera, frames=args.smoke_test)

    from doctor_strange_ar.app import DoctorStrangeApp

    app = DoctorStrangeApp(camera_index=args.camera)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 0
    except Exception as exc:
        # Last-resort guard — camera disconnects are handled inside the loop.
        print(f"Unexpected error (app exiting cleanly): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
