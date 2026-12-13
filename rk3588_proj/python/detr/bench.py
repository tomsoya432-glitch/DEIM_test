#!/usr/bin/env python3
"""Unified latency / throughput benchmark for the DETR-family models."""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detr import MODELS, Detector  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deimv2-n")
    p.add_argument("--all", action="store_true", help="bench every model")
    p.add_argument("--size", type=int, default=0, help="override input size")
    p.add_argument("--repeat", type=int, default=40)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--image", default=None)
    args = p.parse_args()

    import cv2

    keys = list(MODELS) if args.all else [args.model]
    img_path = args.image
    for key in keys:
        try:
            det = Detector(key)
        except Exception as e:  # noqa: BLE001
            print(f"{key:14s} SKIP — {e} (see models/README.txt)")
            continue
        size = args.size or det.spec.size
        if img_path and os.path.exists(img_path):
            img = cv2.imread(img_path)
        else:
            img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)

        det.detect(img)  # warmup

        if args.workers == 1:
            ts = []
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                det.detect(img)
                ts.append((time.perf_counter() - t0) * 1e3)
            ts.sort()
            print(f"{key:14s} size={size:4d} p50={statistics.median(ts):7.1f} ms "
                  f"p95={ts[int(0.95*(len(ts)-1))]:7.1f} ms")
        else:
            n = args.workers
            barrier = threading.Barrier(n + 1)
            counters = [0] * n
            errors = [0] * n

            def worker(i):
                d = Detector(key)          # per-thread instance (rknn ctx is not thread-safe)
                d.detect(img)
                barrier.wait()
                for _ in range(args.repeat):
                    d.detect(img)
                    counters[i] += 1
                d.release()

            ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
            for t in ths:
                t.start()
            barrier.wait()
            t0 = time.perf_counter()
            for t in ths:
                t.join()
            dt = time.perf_counter() - t0
            total = sum(counters)
            print(f"{key:14s} workers={n} frames={total} wall={dt:.2f}s "
                  f"aggregate={total/dt:6.1f} FPS")
        det.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
