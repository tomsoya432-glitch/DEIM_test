import argparse

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

from deploy_postprocess import postprocess


def load_rgb(path, size):
    with Image.open(path) as image:
        array = np.asarray(
            image.convert('RGB').resize((size, size), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
    return array.transpose(2, 0, 1)


def main(args):
    # 优先使用 CUDA provider，不可用时回退到 CPU。
    providers = (
        ['CUDAExecutionProvider', 'CPUExecutionProvider']
        if 'CUDAExecutionProvider' in ort.get_available_providers()
        else ['CPUExecutionProvider']
    )
    session = ort.InferenceSession(args.onnx, providers=providers) # 创建推理会话

    with Image.open(args.vis) as image:
        width, height = image.size
    with Image.open(args.ir) as image:
        if image.size != (width, height):
            raise ValueError('VIS and IR images must have the same size')

    # 六通道顺序为 VIS RGB | IR RGB，batch 固定为 1。
    images = np.concatenate(
        [load_rgb(args.vis, 640), load_rgb(args.ir, 640)], axis=0
    )[None]
    # 从 ORT 模型读取输入名，避免硬编码；deploy ONNX 只有 images 一个输入。
    input_name = session.get_inputs()[0].name
    # 输出为原始 logits [1,300,C] 和归一化 cxcywh boxes [1,300,4]。
    logits, boxes = session.run(None, {input_name: images})

    # 主机端完成 Sigmoid、TopK、类别映射和原图坐标缩放。
    labels, boxes, scores = postprocess(
        torch.from_numpy(logits),
        torch.from_numpy(boxes),
        num_classes=args.num_classes,
        sizes=torch.tensor([[width, height]]),
    )
    keep = scores[0] >= args.threshold
    labels = labels[0][keep]
    boxes = boxes[0][keep]
    scores = scores[0][keep]

    with Image.open(args.vis) as image:
        result = image.convert('RGB')
    draw = ImageDraw.Draw(result)
    for label, box, score in zip(labels, boxes, scores):
        box = box.tolist()
        draw.rectangle(box, outline='red', width=2)
        draw.text((box[0], box[1]), f'{int(label)} {float(score):.2f}', fill='red')

    result.save(args.output)
    print(f'Detections: {len(scores)}')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', required=True, help='single-input deploy ONNX')
    parser.add_argument('--vis', required=True, help='visible image')
    parser.add_argument('--ir', required=True, help='infrared image')
    parser.add_argument('--output', default='onnx_result_deploy.jpg')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--num-classes', type=int, default=1) # LLVIP 数据集
    main(parser.parse_args())
