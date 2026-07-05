"""Training and evaluation engine for Low-Rank Contrastive Prompt Enhancement."""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import DetectionDataset, build_transform, expand_path, load_datasets
from .evaluation import evaluate_ap, predict
from .grounding import encode_prompt, load_groundingdino
from .grounding import forward_lrcpe
from .losses import DetectionCriterion
from .model import (
    ContrastiveProjection,
    PromptEnhancer,
    build_class_token_map,
    compute_contrastive_loss,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_prompt_classes(prompt):
    return [name.strip() for name in prompt.split(".") if name.strip()]


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(path)
    return config


def _device(config):
    requested = config.get("device", "cuda")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "LR-CPE training requires a CUDA GPU, but CUDA is unavailable."
        )
    return torch.device(requested)


def _checkpoint_state(enhancer, projection, iteration, config):
    return {
        "method": "LR-CPE",
        "iteration": iteration,
        "enhancer": enhancer.state_dict(),
        "text_proj": projection.text_proj.state_dict(),
        "image_proj": projection.image_proj.state_dict(),
        "config": {
            key: value
            for key, value in config.items()
            if not key.startswith("_")
        },
    }


def _load_adaptation(checkpoint_path, enhancer, projection=None):
    checkpoint = torch.load(
        expand_path(checkpoint_path), map_location="cpu"
    )
    if isinstance(checkpoint, dict) and "enhancer" in checkpoint:
        enhancer.load_state_dict(checkpoint["enhancer"])
        if projection is not None and "text_proj" in checkpoint:
            projection.text_proj.load_state_dict(checkpoint["text_proj"])
            projection.image_proj.load_state_dict(checkpoint["image_proj"])
    else:
        enhancer.load_state_dict(checkpoint)
    return checkpoint


def _build(config, include_projection=True):
    device = _device(config)
    method = config["method"]
    model_config = config.get("model", {})
    model = load_groundingdino(
        backbone=model_config.get("backbone", "swint"),
        checkpoint=os.path.expandvars(
            model_config.get("checkpoint", "")
        )
        or None,
        device=device,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    enhancer = PromptEnhancer(
        rank_qkv=method.get("rank_qkv", 16),
        rank_ff=method.get("rank_ff", 16),
    ).to(device)
    projection = None
    if include_projection:
        projection = ContrastiveProjection(
            d_in=256,
            d_out=method.get("projection_dim", 128),
        ).to(device)
    return device, model, enhancer, projection


def _category_mapping(prompt, categories):
    names = {
        name.lower(): index
        for index, name in enumerate(parse_prompt_classes(prompt))
    }
    mapping = {
        int(category_id): names[name.lower()]
        for category_id, name in categories.items()
        if name.lower() in names
    }
    if not mapping:
        raise ValueError(
            "No dataset category matches the prompt. "
            f"Categories={categories}, prompt={prompt!r}"
        )
    return mapping


def _run_evaluation(
    model,
    enhancer,
    text_dict,
    evaluation_images,
    device,
    threshold,
):
    detections = predict(
        model,
        enhancer,
        text_dict,
        evaluation_images,
        device,
        box_threshold=threshold,
    )
    return evaluate_ap(evaluation_images, detections)


def train(config, skip_evaluation=False):
    seed = config.get("seed", 42)
    seed_everything(seed)
    device, model, enhancer, projection = _build(config)
    training = config["training"]
    method = config["method"]
    data_config = config["data"]
    train_images, evaluation_images, categories = load_datasets(data_config)
    prompt = config["prompt"]
    text_dict = encode_prompt(model, prompt)
    class_token_map = build_class_token_map(prompt, model.tokenizer)
    category_mapping = _category_mapping(prompt, categories)

    resume = training.get("resume")
    if resume:
        _load_adaptation(resume, enhancer, projection)

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for module in (enhancer, projection)
        for parameter in module.parameters()
    )
    print("Method                  : LR-CPE")
    print(f"Training images         : {len(train_images)}")
    print(f"Evaluation images       : {len(evaluation_images)}")
    print(f"Class-token map         : {class_token_map}")
    print(f"Category-class map      : {category_mapping}")
    print(f"Trainable parameters    : {trainable_parameters:,}")
    print(
        f"Trainable ratio         : "
        f"{100 * trainable_parameters / total_parameters:.6f}%"
    )

    output_dir = Path(config.get("output_dir", "outputs/lrcpe"))
    if not output_dir.is_absolute():
        output_dir = (
            Path(config["_config_path"]).parent.parent / output_dir
        ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                key: value
                for key, value in config.items()
                if not key.startswith("_")
            },
            handle,
            indent=2,
        )

    optimizer = torch.optim.Adam(
        [
            {"params": enhancer.parameters(), "weight_decay": 0.0},
            {
                "params": projection.parameters(),
                "weight_decay": method.get(
                    "projection_weight_decay", 1e-3
                ),
            },
        ],
        lr=training.get("lr", 1e-4),
    )
    criterion = DetectionCriterion()
    dataset = DetectionDataset(
        train_images, build_transform(True), training=True
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=training.get("batch_size", 2),
        shuffle=True,
        num_workers=training.get("num_workers", 0),
        collate_fn=DetectionDataset.collate,
    )
    iterator = iter(loader)
    iterations = training.get("iterations", 6000)
    warmup = max(int(iterations * method.get("warmup_fraction", 0.25)), 1)
    evaluation_interval = training.get("evaluation_interval", 500)
    weights = training.get(
        "loss_weights",
        {"classification": 2.0, "bbox": 5.0, "giou": 2.0},
    )
    history = {
        "loss_ce": [],
        "loss_bbox": [],
        "loss_giou": [],
        "loss_contrastive": [],
        "loss_total": [],
        "evaluation": [],
    }
    best_ap = -1.0
    start_time = dt.datetime.now().isoformat(timespec="seconds")
    enhancer.train()
    projection.train()

    for iteration in tqdm(range(iterations), desc="Training", ascii=True):
        try:
            images, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, targets, _ = next(iterator)

        optimizer.zero_grad()
        predictions = {"pred_boxes": [], "pred_logits": []}
        device_targets, enhanced_texts, p4_features, p4_shapes = [], [], [], []
        for image, target in zip(images, targets):
            target = {
                key: value.to(device) for key, value in target.items()
            }
            boxes, logits, enhanced_text, p4_spatial = forward_lrcpe(
                model,
                enhancer,
                copy.copy(text_dict),
                image.to(device),
            )
            predictions["pred_boxes"].append(boxes)
            predictions["pred_logits"].append(logits)
            device_targets.append(target)
            enhanced_texts.append(enhanced_text)
            p4_features.append(p4_spatial)
            p4_shapes.append(p4_spatial.shape[-2:])

        predictions["pred_boxes"] = torch.stack(
            predictions["pred_boxes"]
        )
        predictions["pred_logits"] = torch.stack(
            predictions["pred_logits"]
        ).unsqueeze(-1)
        losses = criterion(predictions, device_targets)
        detection_loss = (
            weights["classification"] * losses["loss_ce"]
            + weights["bbox"] * losses["loss_bbox"]
            + weights["giou"] * losses["loss_giou"]
        )
        contrastive_weight = method.get("contrastive_weight", 0.05) * min(
            1.0, iteration / warmup
        )
        contrastive_loss = predictions["pred_boxes"].sum() * 0
        if contrastive_weight > 1e-8:
            contrastive_loss = compute_contrastive_loss(
                enhanced_texts,
                p4_features,
                p4_shapes,
                device_targets,
                class_token_map,
                category_mapping,
                projection,
                tau=method.get("temperature", 0.1),
            )
        total_loss = detection_loss + contrastive_weight * contrastive_loss
        total_loss.backward()
        optimizer.step()

        history["loss_ce"].append(float(losses["loss_ce"].detach()))
        history["loss_bbox"].append(float(losses["loss_bbox"].detach()))
        history["loss_giou"].append(float(losses["loss_giou"].detach()))
        history["loss_contrastive"].append(
            float(contrastive_loss.detach())
        )
        history["loss_total"].append(float(total_loss.detach()))

        should_evaluate = (
            not skip_evaluation
            and (
                (iteration + 1) % evaluation_interval == 0
                or iteration + 1 == iterations
            )
        )
        if should_evaluate:
            result = _run_evaluation(
                model,
                enhancer,
                text_dict,
                evaluation_images,
                device,
                config.get("evaluation", {}).get(
                    "box_threshold", 0.05
                ),
            )
            ap, ap50 = result["results"]["overall"]
            history["evaluation"].append(
                {"iteration": iteration + 1, "AP": ap, "AP50": ap50}
            )
            state = _checkpoint_state(
                enhancer, projection, iteration + 1, config
            )
            torch.save(state, output_dir / "last.pth")
            if ap > best_ap:
                best_ap = ap
                torch.save(state, output_dir / "best.pth")
            print(
                f"[iter {iteration + 1}] AP={ap:.4f}, "
                f"AP50={ap50:.4f}, contrastive_weight="
                f"{contrastive_weight:.4f}"
            )
            enhancer.train()
            projection.train()

    state = _checkpoint_state(enhancer, projection, iterations, config)
    torch.save(state, output_dir / "last.pth")
    if skip_evaluation:
        torch.save(state, output_dir / "best.pth")
    log = {
        "method": "LR-CPE",
        "started_at": start_time,
        "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
        "best_AP": None if best_ap < 0 else best_ap,
        "history": history,
    }
    with (output_dir / "train_log.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(log, handle, indent=2)
    print(f"Artifacts saved to: {output_dir}")
    return log


def evaluate(config, checkpoint):
    seed_everything(config.get("seed", 42))
    device, model, enhancer, _ = _build(
        config, include_projection=False
    )
    _load_adaptation(checkpoint, enhancer)
    _, evaluation_images, _ = load_datasets(config["data"])
    text_dict = encode_prompt(model, config["prompt"])
    result = _run_evaluation(
        model,
        enhancer,
        text_dict,
        evaluation_images,
        device,
        config.get("evaluation", {}).get("box_threshold", 0.05),
    )
    print(json.dumps(result["results"], indent=2))
    return result
