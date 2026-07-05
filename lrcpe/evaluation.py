"""Prediction and class-agnostic COCO evaluation."""

from __future__ import annotations

import copy
import json
import os
import tempfile

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from .data import DetectionDataset, build_transform
from .grounding import forward_lrcpe


@torch.no_grad()
def predict(model, enhancer, text_dict, images, device, box_threshold=0.05):
    enhancer.eval()
    dataset = DetectionDataset(images, build_transform(False), training=False)
    detections = []
    for image, metadata in tqdm(dataset, desc="Evaluating", ascii=True):
        boxes, logits, _, _ = forward_lrcpe(
            model, enhancer, copy.copy(text_dict), image.to(device)
        )
        scores = logits.sigmoid()
        keep = scores > box_threshold
        boxes, scores = boxes[keep].cpu(), scores[keep].cpu()
        width, height = metadata["width"], metadata["height"]
        annotations = []
        for box, score in zip(boxes, scores):
            center_x, center_y, box_width, box_height = box.tolist()
            x1 = (center_x - box_width / 2) * width
            y1 = (center_y - box_height / 2) * height
            x2 = (center_x + box_width / 2) * width
            y2 = (center_y + box_height / 2) * height
            annotations.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "bbox_mode": 0,
                    "category_id": 0,
                    "score": float(score),
                }
            )
        prediction = copy.deepcopy(metadata)
        prediction["annotations"] = annotations
        detections.append(prediction)
    return detections


def evaluate_ap(images, detections):
    """Return class-agnostic COCO AP@[.50:.95] and AP50."""
    coco = {
        "info": {},
        "licenses": [],
        "categories": [{"id": 0, "name": "object", "supercategory": ""}],
        "images": [],
        "annotations": [],
    }
    predicted = []
    annotation_id = 1
    for index, (image, detection) in enumerate(
        zip(images, detections), start=1
    ):
        coco["images"].append(
            {
                "id": index,
                "width": image["width"],
                "height": image["height"],
                "file_name": image["file_name"],
            }
        )
        for annotation in image["annotations"]:
            x1, y1, x2, y2 = annotation["bbox"]
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": index,
                    "category_id": 0,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            annotation_id += 1
        for annotation in detection["annotations"]:
            x1, y1, x2, y2 = annotation["bbox"]
            predicted.append(
                {
                    "image_id": index,
                    "category_id": 0,
                    "score": annotation["score"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                }
            )

    ground_truth_file = detection_file = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as handle:
            json.dump(coco, handle)
            ground_truth_file = handle.name
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as handle:
            json.dump(predicted, handle)
            detection_file = handle.name
        ground_truth = COCO(ground_truth_file)
        result = ground_truth.loadRes(detection_file)
        evaluator = COCOeval(ground_truth, result, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return {
            "metrics": ["AP", "AP50"],
            "results": {
                "overall": [
                    float(evaluator.stats[0]),
                    float(evaluator.stats[1]),
                ]
            },
        }
    finally:
        for path in (ground_truth_file, detection_file):
            if path and os.path.exists(path):
                os.unlink(path)
