#!/usr/bin/env python3
"""CLI: record a labeled hand-gesture sample from the webcam.

Examples
--------
  python -m doctor_strange_ar.record_gestures --label "open_palm"
  python -m doctor_strange_ar.record_gestures --label fist --seconds 2.5

Press Q in the preview window to abort.
"""

from __future__ import annotations

import argparse
import time

import cv2

from doctor_strange_ar import config
from doctor_strange_ar.capture import WebcamCapture
from doctor_strange_ar.recording import GestureRecorder
from doctor_strange_ar.tracking import HandTracker


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Record labeled gesture landmark sequences")
    p.add_argument("--label", required=True, help='Gesture name, e.g. "open_palm"')
    p.add_argument("--seconds", type=float, default=2.0, help="Capture duration")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--countdown", type=float, default=1.5, help="Seconds before recording")
    args = p.parse_args(argv)

    rec = GestureRecorder()
    print(f"Get ready to perform: {args.label!r}")
    with WebcamCapture(index=args.camera) as cam, HandTracker() as tracker:
        t_end_cd = time.perf_counter() + args.countdown
        while time.perf_counter() < t_end_cd:
            frame = cam.read()
            if frame is None:
                continue
            left = t_end_cd - time.perf_counter()
            cv2.putText(
                frame,
                f"Recording '{args.label}' in {left:.1f}s",
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (40, 220, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Gesture Recorder", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                cv2.destroyAllWindows()
                return 1

        rec.start()
        t_end = time.perf_counter() + args.seconds
        while time.perf_counter() < t_end:
            frame = cam.read()
            if frame is None:
                continue
            hands = tracker.process(frame)
            rec.push(hands)
            cv2.putText(
                frame,
                f"REC {args.label}  {len(rec._frames)}f",
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (40, 40, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Gesture Recorder", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                rec.cancel()
                cv2.destroyAllWindows()
                return 1

        path = rec.save(args.label)
        print(f"Done → {path}")
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
