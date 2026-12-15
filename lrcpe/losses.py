"""Class-agnostic detection losses used to train CoRA-OVD."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from .grounding import GROUNDINGDINO_ROOT  # noqa: F401
from groundingdino.util import box_ops


class HungarianMatcher(nn.Module):
    def __init__(
        self,
        cost_class=1.0,
        cost_bbox=5.0,
        cost_giou=2.0,
        focal_alpha=0.25,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal_alpha = focal_alpha

    @torch.no_grad()
    def forward(self, outputs, targets):
        batch_size, query_count = outputs["pred_logits"].shape[:2]
        probabilities = outputs["pred_logits"].flatten(0, 1).sigmoid()
        predicted_boxes = outputs["pred_boxes"].flatten(0, 1)
        sizes = [len(target["boxes"]) for target in targets]
        if sum(sizes) == 0:
            empty = torch.empty(0, dtype=torch.int64)
            return [(empty, empty) for _ in targets]

        labels = torch.cat([target["labels"] for target in targets])
        target_boxes = torch.cat([target["boxes"] for target in targets])
        alpha, gamma = self.focal_alpha, 2.0
        negative_cost = (
            (1 - alpha)
            * probabilities.pow(gamma)
            * -(1 - probabilities + 1e-8).log()
        )
        positive_cost = (
            alpha
            * (1 - probabilities).pow(gamma)
            * -(probabilities + 1e-8).log()
        )
        classification_cost = (
            positive_cost[:, labels] - negative_cost[:, labels]
        )
        bbox_cost = torch.cdist(predicted_boxes, target_boxes, p=1)
        giou_cost = -box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(predicted_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes),
        )
        cost = (
            self.cost_class * classification_cost
            + self.cost_bbox * bbox_cost
            + self.cost_giou * giou_cost
        )
        cost = cost.view(batch_size, query_count, -1).cpu()
        assignments = [
            linear_sum_assignment(sample_cost[index])
            for index, sample_cost in enumerate(cost.split(sizes, dim=-1))
        ]
        return [
            (
                torch.as_tensor(source, dtype=torch.int64),
                torch.as_tensor(target, dtype=torch.int64),
            )
            for source, target in assignments
        ]


class DetectionCriterion(nn.Module):
    """Focal classification, L1 box and generalized-IoU losses."""

    def __init__(self, matcher=None, focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.matcher = matcher or HungarianMatcher()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @staticmethod
    def _source_indices(assignments):
        batch_indices = torch.cat(
            [
                torch.full_like(source, batch_index)
                for batch_index, (source, _) in enumerate(assignments)
            ]
        )
        source_indices = torch.cat(
            [source for source, _ in assignments]
        )
        return batch_indices, source_indices

    def forward(self, outputs, targets):
        assignments = self.matcher(outputs, targets)
        number_of_boxes = max(
            sum(len(target["labels"]) for target in targets), 1
        )
        source_logits = outputs["pred_logits"]
        source_index = self._source_indices(assignments)

        one_hot = torch.zeros_like(source_logits)
        if source_index[0].numel():
            one_hot[source_index] = 1.0
        probability = source_logits.sigmoid()
        cross_entropy = F.binary_cross_entropy_with_logits(
            source_logits, one_hot, reduction="none"
        )
        p_t = probability * one_hot + (1 - probability) * (1 - one_hot)
        focal = cross_entropy * (1 - p_t).pow(self.focal_gamma)
        alpha_t = (
            self.focal_alpha * one_hot
            + (1 - self.focal_alpha) * (1 - one_hot)
        )
        loss_ce = (alpha_t * focal).sum() / number_of_boxes

        if source_index[0].numel():
            source_boxes = outputs["pred_boxes"][source_index]
            target_boxes = torch.cat(
                [
                    target["boxes"][target_index]
                    for target, (_, target_index) in zip(
                        targets, assignments
                    )
                ]
            )
            loss_bbox = F.l1_loss(
                source_boxes, target_boxes, reduction="none"
            ).sum() / number_of_boxes
            loss_giou = (
                1
                - torch.diag(
                    box_ops.generalized_box_iou(
                        box_ops.box_cxcywh_to_xyxy(source_boxes),
                        box_ops.box_cxcywh_to_xyxy(target_boxes),
                    )
                )
            ).sum() / number_of_boxes
        else:
            zero = outputs["pred_boxes"].sum() * 0
            loss_bbox, loss_giou = zero, zero

        return {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
        }
