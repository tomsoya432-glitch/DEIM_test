#!/usr/bin/env python3
"""Unified DETR-family inference CLI (image / video)."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detr import MODELS, Detector, draw  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="DETR family on RK3588")
    p.add_argument("--list", action="store_true", help="list available models")
    p.add_argument("--model", default="deimv2-n")
    p.add_argument("--image", default=None)
    p.add_argument("--video", default=None)
    p.add_argument("--out", default=None, help="output path (jpg/mp4)")
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--repeat", type=int, default=1, help="benchmark repeats for images")
    args = p.parse_args()

    if args.list:
        for k, s in MODELS.items():
            print(f"{k:14s} {s.name:44s} {s.note}")
        return 0

    import cv2

    try:
        det = Detector(args.model)
    except Exception as e:  # noqa: BLE001
        print(f"[error] cannot load {args.model}: {e}")
        print("       make sure the .rknn files exist in models/ (see models/README.txt)")
        return 2
    cls = det.spec.classes
    print(f"[model] {args.model}: {det.spec.name} ({det.spec.size}px, {len(cls)} classes)")

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print("cannot read", args.image)
            return 1
        t0 = time.perf_counter()
        dets = det.detect(img, args.conf)
        dt = (time.perf_counter() - t0) * 1e3
        for _ in range(args.repeat - 1):
            dets = det.detect(img, args.conf)
        print(f"[det] {len(dets)} objects, first call {dt:.1f} ms")
        for d in dets[:8]:
            print(f"   {cls[d[5]]:16s} {d[4]:.3f}  [{d[0]:.0f},{d[1]:.0f},{d[2]:.0f},{d[3]:.0f}]")
        out = args.out or "detr_out.jpg"
        cv2.imwrite(out, draw(img, dets, cls))
        print("[out]", out)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print("cannot open", args.video)
            return 1
        writer = None
        n = 0
        t0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = det.detect(frame, args.conf)
            vis = draw(frame, dets, cls)
            if args.out:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                writer.write(vis)
            n += 1
        dt = time.perf_counter() - t0
        print(f"[video] {n} frames, {n/dt:.1f} FPS")
        if writer:
            writer.release()

    det.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
