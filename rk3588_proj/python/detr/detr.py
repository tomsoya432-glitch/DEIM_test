"""Unified DETR-family detector runtime for RK3588.

Supports single-model and split (A=backbone+encoder INT8, B=decoder FP16) pipelines
for: RT-DETR (v4.0.1 / v4.1), DEIMv2 (Atto/Femto/Pico/N), D-FINE-S, RF-DETR-Nano.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.environ.get("DETR_MODELS", os.path.join(_ROOT, "models"))


def _m(name):
    return os.path.join(MODEL_DIR, name)

try:
    from rknnlite.api import RKNNLite
    CORE_ALL = RKNNLite.NPU_CORE_0_1_2
except Exception:  # pragma: no cover - PC fallback
    RKNNLite = None
    CORE_ALL = 0

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

VISDRONE10 = [
    "Pedestrian", "People", "Bicycle", "Car", "Van",
    "Truck", "Tricycle", "Awning-tricycle", "Bus", "Motor",
]

# RF-DETR / COCO 91-id space (index == COCO category id, gaps are unused)
_COCO91_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
               23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
               46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
               65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88,
               89, 90]
COCO91 = ["N/A"] * 91
for _i, _cid in enumerate(_COCO91_IDS):
    COCO91[_cid] = COCO80[_i]


@dataclass
class ModelSpec:
    name: str
    size: int
    classes: list
    kind: str = "single"           # "single" | "split"
    path: str = ""
    a: str = ""
    b: str = ""
    query: int = 300
    conf: float = 0.45
    note: str = ""


MODELS = {
    # ---- RT-DETR (VisDrone 10-class delivery) ----
    "rtdetr-v41": ModelSpec(
        name="RT-DETR v4.1 (INT8 backbone + FP16 decoder)", size=640, classes=VISDRONE10,
        kind="split", query=150,
        a=_m("rtdetr_v41_backbone_int8.rknn"), b=_m("rtdetr_v41_decoder_fp16.rknn"),
        note="70 ms, VisDrone 10 classes, outputs already sigmoid"),
    "rtdetr-v401": ModelSpec(
        name="RT-DETR v4.0.1 (FP16)", size=640, classes=VISDRONE10, kind="single",
        path=_m("rtdetr_tpopt2_mulnpu_nofusemul.rknn"), query=300,
        note="124 ms, VisDrone 10 classes"),
    # ---- DEIMv2 (COCO 80) ----
    "deimv2-n": ModelSpec(
        name="DEIMv2-N (INT8 A + FP16 B)", size=640, classes=COCO80, kind="split", query=300,
        a=_m("A_int8_kl.rknn"), b=_m("B_fp16.rknn"), note="72 ms, COCO"),
    "deimv2-pico": ModelSpec(
        name="DEIMv2-Pico (INT8 A + FP16 B)", size=640, classes=COCO80, kind="split", query=200,
        a=_m("pico_A.rknn"), b=_m("pico_B.rknn"), note="51 ms, COCO"),
    "deimv2-femto": ModelSpec(
        name="DEIMv2-Femto (INT8 A + discrete B)", size=416, classes=COCO80, kind="split", query=150,
        a=_m("femto_A.rknn"), b=_m("femto_B.rknn"), note="40 ms, COCO"),
    "deimv2-atto": ModelSpec(
        name="DEIMv2-Atto (FP16)", size=320, classes=COCO80, kind="single", query=100,
        path=_m("atto_fp16.rknn"), note="25 ms, COCO"),
    # ---- D-FINE ----
    "dfine-n": ModelSpec(
        name="D-FINE-N (INT8 A + FP16 B)", size=640, classes=COCO80, kind="split", query=300,
        a=_m("dfine_n_A.rknn"), b=_m("dfine_n_B.rknn"), note="70 ms, COCO (AP 42.8)"),
    "dfine-s": ModelSpec(
        name="D-FINE-S (FP16)", size=640, classes=COCO80, kind="single", query=300,
        path=_m("dfine_s_fp16.rknn"), note="150 ms, COCO"),
    # ---- RF-DETR ----
    "rfdetr-nano": ModelSpec(
        name="RF-DETR-Nano (fold4d FP16)", size=384, classes=COCO91, kind="single", query=300,
        path=_m("rfdetr-nano_fold4d_fp16.rknn"), note="182 ms, COCO 91-id"),
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Letterbox:
    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        h, w = img.shape[:2]
        scale = min(self.size / h, self.size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        import cv2
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        top = (self.size - nh) // 2
        left = (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, scale, left, top


def _nchw(a):
    a = np.asarray(a)
    if a.ndim == 4 and a.shape[1] < a.shape[3]:
        return np.ascontiguousarray(a.transpose(0, 3, 1, 2))
    return np.ascontiguousarray(a)


class Detector:
    def __init__(self, key: str, core_mask=None):
        if key not in MODELS:
            raise KeyError(f"unknown model {key!r}; available: {sorted(MODELS)}")
        self.spec = MODELS[key]
        self.key = key
        mask = CORE_ALL if core_mask is None else core_mask
        self.rt = []
        if self.spec.kind == "single":
            self.rt.append(self._load(self.spec.path, mask))
        else:
            self.rt.append(self._load(self.spec.a, mask))
            self.rt.append(self._load(self.spec.b, mask))
        self.lb = Letterbox(self.spec.size)

    @staticmethod
    def _load(path, mask):
        if RKNNLite is None:
            raise RuntimeError("rknnlite not available (run on the board)")
        r = RKNNLite()
        if r.load_rknn(path) != 0:
            raise RuntimeError(f"load failed: {path}")
        if r.init_runtime(core_mask=mask) != 0:
            raise RuntimeError(f"init failed: {path}")
        return r

    def release(self):
        for r in self.rt:
            try:
                r.release()
            except Exception:
                pass
        self.rt = []

    # ---------- inference ----------
    def _forward(self, u8):
        if self.spec.kind == "single":
            return self.rt[0].inference(inputs=[u8], data_format="nhwc")
        feats = self.rt[0].inference(inputs=[u8], data_format="nhwc")
        ins = [_nchw(t) for t in feats]
        return self.rt[1].inference(inputs=ins, data_format="nchw")

    def detect(self, img_bgr, conf=None):
        conf = self.spec.conf if conf is None else conf
        canvas, scale, left, top = self.lb(img_bgr)
        import cv2
        u8 = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)[None]
        outs = self._forward(u8)
        dets = self._decode(outs, conf)
        # map letterbox -> original image
        res = []
        h, w = img_bgr.shape[:2]
        for x1, y1, x2, y2, s, c in dets:
            x1 = (x1 - left) / scale
            y1 = (y1 - top) / scale
            x2 = (x2 - left) / scale
            y2 = (y2 - top) / scale
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 - x1 > 1 and y2 - y1 > 1:
                res.append([float(x1), float(y1), float(x2), float(y2), float(s), int(c)])
        return res

    # ---------- decode ----------
    def _decode(self, outs, conf):
        arrs = [np.asarray(o) for o in outs]
        if self.key.startswith("rtdetr"):
            return self._decode_rtdetr(arrs, conf)
        return self._decode_deim(arrs, conf)

    def _decode_deim(self, arrs, conf):
        """DEIMv2 / D-FINE / RF-DETR: (1,Q,4) boxes + (1,Q,C) logits (pre-sigmoid)."""
        boxes = next(a for a in arrs if a.shape[-1] == 4 and a.ndim == 3)
        logits = next(a for a in arrs if a.ndim == 3 and a.shape[-1] == len(self.spec.classes))
        boxes = boxes.reshape(-1, 4).astype(np.float32)
        scores = sigmoid(logits.reshape(-1, logits.shape[-1]).astype(np.float32))
        cls = scores.argmax(-1)
        sc = scores.max(-1)
        keep = sc > conf
        s = self.spec.size
        cx, cy, bw, bh = boxes[:, 0] * s, boxes[:, 1] * s, boxes[:, 2] * s, boxes[:, 3] * s
        x1, y1 = cx - bw / 2, cy - bh / 2
        x2, y2 = cx + bw / 2, cy + bh / 2
        return [[x1[i], y1[i], x2[i], y2[i], sc[i], cls[i]] for i in np.where(keep)[0]]

    def _decode_rtdetr(self, arrs, conf):
        """RT-DETR deploy: boxes (1,1,Q,4) normalized + logits (1,1,Q,C) post-sigmoid."""
        n = len(self.spec.classes)
        boxes = next((a for a in arrs if a.ndim == 3 and a.shape[-1] == 4), None)
        if boxes is None:
            boxes = next(a for a in arrs if a.shape[-1] == 4 and a.size > 4)
        logits = next((a for a in arrs if a.ndim == 3 and a.shape[-1] == n), None)
        if logits is None:
            logits = next(a for a in arrs if a.shape[-1] == n)
        boxes = boxes.reshape(-1, 4).astype(np.float32)
        logits = sigmoid(logits.reshape(-1, len(self.spec.classes)).astype(np.float32))
        cls = logits.argmax(-1)
        sc = logits.max(-1)
        keep = sc > conf
        s = self.spec.size
        cx, cy, bw, bh = boxes[:, 0] * s, boxes[:, 1] * s, boxes[:, 2] * s, boxes[:, 3] * s
        return [[cx[i] - bw[i] / 2, cy[i] - bh[i] / 2,
                 cx[i] + bw[i] / 2, cy[i] + bh[i] / 2, sc[i], cls[i]] for i in np.where(keep)[0]]


def draw(img, dets, classes, color=(0, 255, 0)):
    import cv2
    for x1, y1, x2, y2, s, c in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, color, 2)
        name = classes[c] if 0 <= c < len(classes) else str(c)
        label = f"{name} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw, p1[1]), color, -1)
        cv2.putText(img, label, (p1[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img
