import torch
from torchvision.ops import box_convert


def postprocess(logits, boxes, num_classes, sizes=None, topk=300):
    """Decode raw deploy outputs; boxes are normalized cxcywh."""
    scores = torch.sigmoid(logits).flatten(1)
    scores, index = scores.topk(topk, dim=-1)
    labels = index % num_classes
    boxes = boxes.gather(
        1, (index // num_classes).unsqueeze(-1).expand(-1, -1, 4)
    )
    boxes = box_convert(boxes, 'cxcywh', 'xyxy')
    if sizes is not None:
        sizes = torch.as_tensor(sizes, dtype=boxes.dtype, device=boxes.device)
        boxes = boxes * sizes.repeat(1, 2).unsqueeze(1)
    return labels, boxes, scores
