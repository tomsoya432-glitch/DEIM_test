#!/usr/bin/env python3
"""GMR-DETR（M3FD，vis/ir 双输入）RK3588 推理与可视化。"""
import argparse
import os
import time

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join(_ROOT, "models", "gmrdetr_m3fd_fp16.rknn")
CLASSES = ["People", "Car", "Bus", "Truck", "Motorcycle", "Lamp"]
# 与 tools/visualization/m3fd_method_comparison.py 一致的 M3FD 类别配色（BGR）
CLASS_COLORS = [
    (0, 216, 0),     # People: #00D800
    (42, 42, 255),   # Car: #FF2A2A
    (0, 165, 255),   # Bus: #FFA500
    (243, 150, 33),  # Truck: #2196F3
    (213, 213, 0),   # Motorcycle: #00D5D5
    (208, 0, 208),   # Lamp: #D000D0
]
SIZE = 640

try:
    from rknnlite.api import RKNNLite
except Exception:  # PC 上仅导入本模块时没有 rknnlite
    RKNNLite = None


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _prep(img_bgr):
    """BGR → RGB，平铺缩放到 640（与训练时的 Resize 一致），返回 NHWC uint8。"""
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb)[None]


class Detector:
    def __init__(self, path, core_mask=None):
        if RKNNLite is None:
            raise RuntimeError("rknnlite 不可用（需要在板端运行）")
        self.rt = RKNNLite()
        if self.rt.load_rknn(path) != 0:
            raise RuntimeError(f"load failed: {path}")
        mask = RKNNLite.NPU_CORE_0_1_2 if core_mask is None else core_mask
        if self.rt.init_runtime(core_mask=mask) != 0:
            raise RuntimeError(f"init failed: {path}")

    def release(self):
        self.rt.release()

    def detect(self, vis_bgr, ir_bgr, conf=0.45):
        """返回 [x1, y1, x2, y2, score, class_id]，坐标是 vis 原图尺度。"""
        h, w = vis_bgr.shape[:2]
        logits, boxes = self.rt.inference(
            inputs=[_prep(vis_bgr), _prep(ir_bgr)], data_format="nhwc")

        scores = sigmoid(logits.reshape(-1, len(CLASSES)))
        cls, sc = scores.argmax(1), scores.max(1)
        keep = sc > conf
        b = boxes.reshape(-1, 4)[keep] * SIZE
        x1 = np.clip((b[:, 0] - b[:, 2] / 2) * w / SIZE, 0, w)
        y1 = np.clip((b[:, 1] - b[:, 3] / 2) * h / SIZE, 0, h)
        x2 = np.clip((b[:, 0] + b[:, 2] / 2) * w / SIZE, 0, w)
        y2 = np.clip((b[:, 1] + b[:, 3] / 2) * h / SIZE, 0, h)
        sc_k, cls_k = sc[keep], cls[keep]
        return [[x1[k], y1[k], x2[k], y2[k], sc_k[k], cls_k[k]]
                for k in range(len(sc_k))]


def draw(img, dets):
    for x1, y1, x2, y2, s, c in dets:
        color = CLASS_COLORS[int(c) % len(CLASS_COLORS)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, color, 2)
        label = f"{CLASSES[c]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw, p1[1]), color, -1)
        cv2.putText(img, label, (p1[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def main():
    p = argparse.ArgumentParser(description="GMR-DETR on RK3588")
    p.add_argument("--model", default=DEFAULT_MODEL, help=".rknn 路径")
    p.add_argument("--vis", required=True, help="可见光图")
    p.add_argument("--ir", required=True, help="红外图")
    p.add_argument("--out", default="gmrdetr_out.jpg")
    p.add_argument("--conf", type=float, default=0.45)
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()

    vis, ir = cv2.imread(args.vis), cv2.imread(args.ir)
    if ir.shape != vis.shape:
        ir = cv2.resize(ir, (vis.shape[1], vis.shape[0]))

    det = Detector(args.model)
    t0 = time.perf_counter()
    for _ in range(args.repeat):
        dets = det.detect(vis, ir, args.conf)
    print(f"[det] {len(dets)} objects, {(time.perf_counter() - t0) * 1e3 / args.repeat:.1f} ms/frame")
    for d in dets[:8]:
        print(f"   {CLASSES[d[5]]:12s} {d[4]:.3f}  [{d[0]:.0f},{d[1]:.0f},{d[2]:.0f},{d[3]:.0f}]")
    cv2.imwrite(args.out, draw(vis, dets))
    print("[out]", args.out)
    det.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
