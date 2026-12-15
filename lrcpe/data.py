"""Dataset loaders for CoRA-OVD."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import torchvision.transforms as TV
from PIL import Image

from .grounding import GROUNDINGDINO_ROOT  # noqa: F401

import groundingdino.datasets.transforms as GD


def expand_path(path):
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if "$" in str(expanded):
        raise ValueError(f"Unresolved environment variable in path: {path}")
    return expanded.resolve()


def _convert_coco(annotation_file, image_dir):
    with Path(annotation_file).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    images = {
        image["id"]: {
            "file_name": str(Path(image_dir) / image["file_name"]),
            "image_id": image["id"],
            "video_id": str(image["id"]),
            "height": image["height"],
            "width": image["width"],
            "annotations": [],
        }
        for image in payload["images"]
    }
    categories = {
        int(category["id"]): category.get("name", str(category["id"]))
        for category in payload.get("categories", [])
    }
    for annotation in payload["annotations"]:
        image_id = annotation["image_id"]
        if image_id not in images:
            continue
        x, y, width, height = annotation["bbox"]
        item = copy.deepcopy(annotation)
        item["bbox"] = [x, y, x + width, y + height]
        item["bbox_mode"] = 0
        item["real_category_id"] = int(annotation.get("category_id", 0))
        item["category_id"] = 0
        images[image_id]["annotations"].append(item)
    result = [image for image in images.values() if image["annotations"]]
    for index, image in enumerate(result, start=1):
        image["image_id"] = index
    return result, categories


def load_odinw(data_config):
    root = expand_path(data_config["root"])
    dataset = data_config["dataset"]
    train_dir = root / dataset / "train"
    eval_split = data_config.get("eval_split", "test")
    eval_dir = root / dataset / eval_split
    train, categories = _convert_coco(
        train_dir / "_annotations.coco.json", train_dir
    )
    evaluation, _ = _convert_coco(
        eval_dir / "_annotations.coco.json", eval_dir
    )
    sample_count = data_config.get(
        "train_samples", 10 if len(train) < 500 else 50
    )
    selected = set(
        random.Random(data_config.get("seed", 42)).sample(
            range(len(train)), sample_count
        )
    )
    return [
        image for index, image in enumerate(train) if index in selected
    ], evaluation, categories


def load_rareplanes(data_config):
    root = expand_path(data_config["root"])
    metadata = root / "real" / "metadata_annotations"
    train, _ = _convert_coco(
        metadata / "RarePlanes_Train_Coco_Annotations_tiled.json",
        root / "real" / "train" / "PS-RGB_tiled",
    )
    evaluation, _ = _convert_coco(
        metadata / "RarePlanes_Test_Coco_Annotations_tiled.json",
        root / "real" / "test" / "PS-RGB_tiled",
    )
    sample_count = data_config.get("train_samples", 50)
    selected_indices = set(
        random.Random(data_config.get("seed", 42)).sample(
            range(len(train)), sample_count
        )
    )
    selected = [
        image
        for index, image in enumerate(train)
        if index in selected_indices
    ]
    for image in selected:
        for annotation in image["annotations"]:
            annotation["real_category_id"] = 0
    return selected, evaluation, {0: "plane"}


def load_hoist(data_config):
    root = expand_path(data_config["root"])
    with (root / "annotations" / "train.json").open() as handle:
        payload = json.load(handle)
    videos = {video["id"]: video["name"] for video in payload["videos"]}
    images = {
        image["id"]: {
            **image,
            "video_id": videos[image["video_id"]],
            "file_name": str(root / "train" / "JPEGImages" / image["file_name"]),
            "annotations": [],
        }
        for image in payload["images"]
    }
    for annotation in payload["annotations"]:
        if annotation["image_id"] not in images:
            continue
        x, y, width, height = annotation["bbox"]
        if width < 1 or height < 1:
            continue
        images[annotation["image_id"]]["annotations"].append(
            {
                "bbox": [x, y, x + width, y + height],
                "bbox_mode": 0,
                "category_id": 0,
                "real_category_id": 0,
            }
        )
    grouped = {}
    for image in images.values():
        grouped.setdefault(image["video_id"], []).append(image)
    grouped = {
        key: sorted(value, key=lambda item: item["file_name"])
        for key, value in grouped.items()
        if len(value) >= 5
    }
    video_ids = sorted(
        grouped,
        key=lambda value: hashlib.md5(value.encode()).hexdigest(),
    )
    split = len(video_ids) // 2
    train_ids, test_ids = set(video_ids[:split]), set(video_ids[split:])
    shot = data_config.get("shot", 1)
    train = [
        image
        for video_id in train_ids
        for image in grouped[video_id][:shot]
    ]
    evaluation = [
        image
        for video_id in test_ids
        for image in grouped[video_id][shot:]
    ]
    return train, evaluation, {0: "hand-held object"}


def load_datasets(data_config):
    loader = {
        "odinw": load_odinw,
        "rareplanes": load_rareplanes,
        "hoist": load_hoist,
    }.get(data_config["type"])
    if loader is None:
        raise ValueError(f"Unsupported data type: {data_config['type']}")
    return loader(data_config)


class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self, images, transform, training=True):
        self.images = images
        self.transform = transform
        self.training = training

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        metadata = self.images[index]
        image = Image.open(metadata["file_name"]).convert("RGB")
        tensor, _ = self.transform(image, None)
        if not self.training:
            return tensor, copy.deepcopy(metadata)
        boxes, labels, real_labels = [], [], []
        for annotation in metadata["annotations"]:
            x1, y1, x2, y2 = annotation["bbox"]
            boxes.append(
                [
                    (x1 + x2) / 2 / metadata["width"],
                    (y1 + y2) / 2 / metadata["height"],
                    (x2 - x1) / metadata["width"],
                    (y2 - y1) / metadata["height"],
                ]
            )
            labels.append(0)
            real_labels.append(annotation.get("real_category_id", 0))
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "real_labels": torch.tensor(real_labels, dtype=torch.long),
        }
        return tensor, target, metadata["video_id"]

    @staticmethod
    def collate(batch):
        return tuple(map(list, zip(*batch)))


class Sharpness:
    def __init__(self):
        self.transform = TV.RandomAdjustSharpness(0.8, p=0.25)

    def __call__(self, image, target=None):
        return self.transform(image), target


class ColorJitter:
    def __init__(self):
        self.transform = TV.ColorJitter(brightness=0.1, hue=0.1)

    def __call__(self, image, target=None):
        return self.transform(image), target


def build_transform(training):
    transforms = [GD.RandomResize([800], max_size=1333), GD.ToTensor()]
    if training:
        transforms.extend([Sharpness(), ColorJitter()])
    transforms.append(
        GD.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )
    )
    return GD.Compose(transforms)
