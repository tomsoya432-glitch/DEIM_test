"""Paired VIS/IR COCO datasets. Input channel order: VIS RGB | IR RGB."""

import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

from .coco_dataset import CocoDetection
from .._misc import convert_to_tv_tensor


__all__ = ["FLIRDataset", "LLVIPDataset", "M3FDDataset"]
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _read_rgb(path):
    with Image.open(path) as img:
        return pil_to_tensor(img.convert("RGB"))


def _index_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"图像目录不存在：{folder}")
    files = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTS:
            if path.stem in files:
                raise ValueError(f"重复图像文件名：{path.stem}")
            files[path.stem] = path
    return files


def _find_dir(root, split, names):
    for name in names:
        folder = root / split / name
        if folder.is_dir():
            return folder
    raise FileNotFoundError(f"找不到 {split} 图像目录：{names}")


class _IRVISDataset(CocoDetection):
    ROOT = ""
    CLASSES = ()
    CATEGORY_ALIASES = {}
    VIS_DIRS = ("vis",)
    IR_DIRS = ("inf",)

    def __init__(self, root="", split="train", transforms=None,
                 ann_file=None, input_size=(640, 640)):
        root = Path(root or self.ROOT)
        vis_dir = _find_dir(root, split, self.VIS_DIRS)
        ir_dir = _find_dir(root, split, self.IR_DIRS)
        ann_file = Path(ann_file) if ann_file else root / "annotations" / f"{split}.json"

        super().__init__(
            img_folder=str(vis_dir),
            ann_file=str(ann_file),
            transforms=transforms,
            return_masks=False,
            remap_mscoco_category=False,
        )

        self.input_size = tuple(input_size) if input_size else None
        self.resize = v2.Resize(self.input_size, antialias=True) if self.input_size else None

        # COCO category ID -> fixed model label ID
        name_to_label = {name.casefold(): i for i, name in enumerate(self.CLASSES)}
        self._category_to_label = {}
        ignored_categories = []
        for cat in self.categories:
            name = str(cat["name"]).strip().casefold()
            name = self.CATEGORY_ALIASES.get(name, name)
            if name not in name_to_label:
                ignored_categories.append(cat["name"])
                continue
            self._category_to_label[int(cat["id"])] = name_to_label[name]
        if ignored_categories:
            print(
                f"[WARN] {type(self).__name__}: categories {ignored_categories} "
                "are not in CLASSES and their annotations will be ignored."
            )
        if not self._category_to_label:
            raise ValueError("没有类别名称与 CLASSES 匹配。")

        # Keep training targets and the COCO evaluation ground truth consistent.
        selected_ids = set(self._category_to_label)
        self.coco.dataset["annotations"] = [
            ann for ann in self.coco.dataset["annotations"]
            if ann["category_id"] in selected_ids
        ]
        self.coco.dataset["categories"] = [
            cat for cat in self.coco.dataset["categories"]
            if cat["id"] in selected_ids
        ]
        self.coco.createIndex()

        vis_files, ir_files = _index_images(vis_dir), _index_images(ir_dir)
        self._pairs = {}
        for image_id in self.ids:
            filename = self.coco.imgs[image_id]["file_name"]
            stem = Path(filename).stem
            if stem not in vis_files or stem not in ir_files:
                raise FileNotFoundError(f"缺少 VIS/IR 配对图像：{filename}")
            self._pairs[image_id] = (vis_files[stem], ir_files[stem])

        self.filenames = [self._pairs[i][0].name for i in self.ids]

    def set_epoch(self, epoch):
        super().set_epoch(int(epoch))
        return self

    @property
    def category2label(self):
        return dict(self._category_to_label)

    @property
    def label2category(self):
        return {v: k for k, v in self._category_to_label.items()}

    def load_item(self, index):
        image_id = self.ids[index]
        vis_path, ir_path = self._pairs[image_id]
        vis, ir = _read_rgb(vis_path), _read_rgb(ir_path)

        if vis.shape[-2:] != ir.shape[-2:]:
            raise ValueError(f"VIS/IR 尺寸不一致：{vis_path.name}")

        h, w = vis.shape[-2:]
        with Image.open(vis_path) as vis_img:
            _, target = self.prepare(
                vis_img,
                {"image_id": image_id,
                 "annotations": self.coco.imgToAnns.get(image_id, [])},
                category2label=self._category_to_label,
            )

        target["idx"] = torch.tensor([index], dtype=torch.int64)
        target["boxes"] = convert_to_tv_tensor(
            target["boxes"], key="boxes", spatial_size=(h, w)
        )
        return tv_tensors.Image(torch.cat((vis, ir), dim=0)), target

    def _finish(self, image, target):
        image = image.as_subclass(torch.Tensor)
        if image.dtype == torch.uint8:
            image = image.float().div_(255)
        elif not image.is_floating_point():
            raise TypeError(f"不支持的图像类型：{image.dtype}")

        boxes = target.get("boxes")
        if boxes is not None and "area" in target:
            height, width = image.shape[-2:]
            if isinstance(boxes, tv_tensors.BoundingBoxes):
                if boxes.format == tv_tensors.BoundingBoxFormat.XYXY:
                    area = ((boxes[:, 2] - boxes[:, 0]) *
                            (boxes[:, 3] - boxes[:, 1]))
                else:
                    area = boxes[:, 2:].prod(dim=1) * height * width
            else:
                area = boxes[:, 2:].prod(dim=1) * height * width
            target["area"] = area
        return image, target

    def __getitem__(self, index):
        image, target = self.load_item(index)
        if self._transforms is not None:
            image, target, _ = self._transforms(image, target, self)
        elif self.resize is not None:
            image, target = self.resize(image, target)
        return self._finish(image, target)


class FLIRDataset(_IRVISDataset):
    ROOT = "/home/jzchen/workspace/det/datasets/FLIR_aligned"
    CLASSES = ("person", "bicycle", "car")


class LLVIPDataset(_IRVISDataset):
    ROOT = "/home/jzchen/workspace/det/datasets/LLVIP"
    CLASSES = ("person",)


class M3FDDataset(_IRVISDataset):
    ROOT = "/scratch/jzchen/workspace/det/datasets/M3FD_Detection"
    VIS_DIRS = ("vis", "vi", "visible")
    IR_DIRS = ("inf", "ir", "infrared")
    CLASSES = ("People", "Car", "Bus", "Truck", "Motorcycle", "Lamp")
    CATEGORY_ALIASES = {"person": "people", "pedestrian": "people"}

    def __init__(self, root="", split="train", transforms=None, ann_file=None,
                 input_size=(320, 320), patches_per_epoch=151000, train_patch=True,
                 patch_strategy="random", min_patch_coverage=0.0,
                 max_patch_coverage_attempts=20):
        self.train_patch = split == "train" and train_patch
        self.patch_strategy = patch_strategy
        if self.train_patch and patch_strategy not in ("random", "object"):
            raise ValueError("patch_strategy 必须为 'random' 或 'object'")
        if not 0 <= min_patch_coverage <= 1:
            raise ValueError("min_patch_coverage 必须在 [0, 1] 内")
        self.min_patch_coverage = float(min_patch_coverage)
        self.max_patch_coverage_attempts = int(max_patch_coverage_attempts)
        if self.max_patch_coverage_attempts <= 0:
            raise ValueError("max_patch_coverage_attempts 必须大于 0")
        super().__init__(root, split, transforms, ann_file, input_size)
        self.patches_per_epoch = int(patches_per_epoch)
        if self.patches_per_epoch <= 0:
            raise ValueError("patches_per_epoch 必须大于 0")
        self._patch_source_indices = [
            index for index, image_id in enumerate(self.ids)
            if self.coco.imgs[image_id]["width"] >= self.input_size[1]
            and self.coco.imgs[image_id]["height"] >= self.input_size[0]
        ] if self.train_patch else list(range(super().__len__()))
        if not self._patch_source_indices:
            raise ValueError("没有尺寸不小于在线裁剪窗口的原图")

    def __len__(self):
        return self.patches_per_epoch if self.train_patch else super().__len__()

    def _sample_crop(self, target):
        crop_h, crop_w = self.input_size
        h, w = target["boxes"].canvas_size
        boxes = target["boxes"]

        if self.patch_strategy == "object" and len(boxes):
            object_index = random.randrange(len(boxes))
            cx = (boxes[object_index, 0] + boxes[object_index, 2]) / 2
            cy = (boxes[object_index, 1] + boxes[object_index, 3]) / 2
            top = round(float(cy) - crop_h / 2)
            left = round(float(cx) - crop_w / 2)
        else:
            top = random.randint(0, h - crop_h)
            left = random.randint(0, w - crop_w)

        crop = torch.tensor([left, top, left + crop_w, top + crop_h])
        attempts = self.max_patch_coverage_attempts if self.min_patch_coverage > 0 else 1
        best_crop, best_coverage = crop, -1.0
        for _ in range(attempts):
            top = min(max(int(crop[1]), 0), h - crop_h)
            left = min(max(int(crop[0]), 0), w - crop_w)
            crop = torch.tensor([left, top, left + crop_w, top + crop_h])
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            intersection_w = (torch.minimum(boxes[:, 2], crop[2]) -
                              torch.maximum(boxes[:, 0], crop[0])).clamp(min=0)
            intersection_h = (torch.minimum(boxes[:, 3], crop[3]) -
                              torch.maximum(boxes[:, 1], crop[1])).clamp(min=0)
            coverage = float((intersection_w * intersection_h / area.clamp(min=1)).mean())
            if coverage > best_coverage:
                best_crop, best_coverage = crop, coverage
            if coverage >= self.min_patch_coverage:
                best_crop = crop
                break
            crop = torch.tensor([
                random.randint(0, w - crop_w), random.randint(0, h - crop_h),
                crop_w, crop_h,
            ])
            crop[2:] += crop[:2]
        return int(best_crop[1]), int(best_crop[0])

    def _load_patch(self, index):
        source_count = len(self._patch_source_indices)
        source_index = index % source_count
        if self.epoch >= 0:
            source_index = random.Random(
                self.epoch * self.patches_per_epoch + index
            ).randrange(source_count)
        source_index = self._patch_source_indices[source_index]
        image, target = self.load_item(source_index)
        top, left = self._sample_crop(target)
        crop_h, crop_w = self.input_size

        image = v2.functional.crop(image, top, left, crop_h, crop_w)
        target["boxes"] = v2.functional.crop(target["boxes"], top, left, crop_h, crop_w)
        target["instances"] = torch.stack([
            target["labels"].float(), target["area"], target["iscrowd"].float()
        ], dim=1)
        image, target = v2.SanitizeBoundingBoxes(
            labels_getter=lambda inputs: inputs[1]["instances"]
        )(image, target)
        instances = target.pop("instances")
        target["labels"] = instances[:, 0].long()
        target["area"] = (target["boxes"][:, 2] - target["boxes"][:, 0]) * (
            target["boxes"][:, 3] - target["boxes"][:, 1]
        )
        target["iscrowd"] = instances[:, 2].long()
        target["orig_size"] = torch.tensor([crop_w, crop_h], dtype=torch.int64)
        return image, target

    def __getitem__(self, index):
        if not self.train_patch:
            return super().__getitem__(index)

        image, target = self._load_patch(index)
        if self._transforms is not None:
            image, target, _ = self._transforms(image, target, self)
        target["orig_size"] = torch.tensor(
            [image.shape[-1], image.shape[-2]], dtype=torch.int64
        )
        return self._finish(image, target)
