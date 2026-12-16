#!/usr/bin/env python3
"""GMR-DETR 延迟 / 吞吐测试（随机输入，只看时间）。"""
import argparse
import statistics
import threading
import time

import numpy as np

from infer import SIZE, Detector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeat", type=int, default=40)
    p.add_argument("--workers", type=int, default=1, help="多线程吞吐；每线程独立实例")
    args = p.parse_args()

    vis = np.random.randint(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
    ir = np.random.randint(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)

    if args.workers == 1:
        det = Detector()
        det.detect(vis, ir)
        ts = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            det.detect(vis, ir)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        print(f"p50={statistics.median(ts):7.1f} ms  p95={ts[int(0.95 * (len(ts) - 1))]:7.1f} ms")
        det.release()
        return 0

    n = args.workers
    counters = [0] * n
    barrier = threading.Barrier(n + 1)

    def worker(i):
        d = Detector()  # rknn ctx 非线程安全，每线程一个实例
        d.detect(vis, ir)
        barrier.wait()
        for _ in range(args.repeat):
            d.detect(vis, ir)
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
    print(f"workers={n} frames={total} wall={dt:.2f}s aggregate={total / dt:6.1f} FPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
