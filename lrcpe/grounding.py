"""Minimal GroundingDINO integration used by CoRA-OVD."""

# ruff: noqa: E402 -- imports follow the configurable sys.path setup.

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch


DEFAULT_GROUNDINGDINO_ROOT = (
    Path(__file__).resolve().parents[1] / "third_party" / "GroundingDINO"
)
GROUNDINGDINO_ROOT = Path(
    os.environ.get("GROUNDINGDINO_ROOT", DEFAULT_GROUNDINGDINO_ROOT)
).expanduser().resolve()
if not GROUNDINGDINO_ROOT.exists():
    raise RuntimeError(
        "GroundingDINO was not found. Clone it into "
        f"{DEFAULT_GROUNDINGDINO_ROOT} or set GROUNDINGDINO_ROOT."
    )
sys.path.insert(0, str(GROUNDINGDINO_ROOT))

from groundingdino.models import build_model
from groundingdino.models.GroundingDINO.bertwarper import (
    generate_masks_with_special_tokens_and_transfer_map,
)
from groundingdino.util.misc import (
    NestedTensor,
    inverse_sigmoid,
    nested_tensor_from_tensor_list,
)
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict


def load_groundingdino(backbone="swint", checkpoint=None, device="cuda"):
    if backbone != "swint":
        raise ValueError("The public CoRA-OVD release currently supports Swin-T.")
    config_file = (
        GROUNDINGDINO_ROOT
        / "groundingdino/config/GroundingDINO_SwinT_OGC.py"
    )
    checkpoint = Path(
        checkpoint
        or GROUNDINGDINO_ROOT / "groundingdino_swint_ogc.pth"
    ).expanduser()
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing GroundingDINO checkpoint: {checkpoint}"
        )
    args = SLConfig.fromfile(str(config_file))
    args.use_checkpoint = False
    args.use_transformer_ckpt = False
    model = build_model(args)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(clean_state_dict(state["model"]), strict=False)
    return model.to(device)


@torch.no_grad()
def encode_prompt(model, prompt):
    caption = prompt.lower().strip()
    if not caption.endswith("."):
        caption += "."
    tokenized = model.tokenizer(
        [caption], padding="longest", return_tensors="pt"
    ).to(next(model.parameters()).device)
    masks, position_ids, _ = generate_masks_with_special_tokens_and_transfer_map(
        tokenized, model.specical_tokens, model.tokenizer
    )
    if masks.shape[1] > model.max_text_len:
        masks = masks[:, : model.max_text_len, : model.max_text_len]
        position_ids = position_ids[:, : model.max_text_len]
        for key in ["input_ids", "attention_mask", "token_type_ids"]:
            tokenized[key] = tokenized[key][:, : model.max_text_len]
    encoder_input = {
        key: value for key, value in tokenized.items() if key != "attention_mask"
    }
    encoder_input["attention_mask"] = masks
    encoder_input["position_ids"] = position_ids
    bert_output = model.bert(**encoder_input)
    encoded_text = model.feat_map(bert_output["last_hidden_state"])
    text_token_mask = tokenized.attention_mask.bool()
    return {
        "caption": caption,
        "tokenized_input_ids": tokenized["input_ids"],
        "tokenized_type_ids": tokenized["token_type_ids"],
        "encoded_text": encoded_text,
        "text_token_mask": text_token_mask,
        "position_ids": position_ids,
        "text_self_attention_masks": masks,
    }


def forward_lrcpe(model, enhancer, text_dict, image):
    """Forward one normalized image and preserve gradients to the enhancer."""
    with torch.no_grad():
        nested = nested_tensor_from_tensor_list(image.unsqueeze(0))
        features, positions = model.backbone(nested)
        sources, masks = [], []
        for level, feature in enumerate(features):
            source, mask = feature.decompose()
            sources.append(model.input_proj[level](source))
            masks.append(mask)
        if model.num_feature_levels > len(sources):
            original_levels = len(sources)
            for level in range(original_levels, model.num_feature_levels):
                source = (
                    model.input_proj[level](features[-1].tensors)
                    if level == original_levels
                    else model.input_proj[level](sources[-1])
                )
                mask = torch.nn.functional.interpolate(
                    nested.mask[None].float(), size=source.shape[-2:]
                ).to(torch.bool)[0]
                position = model.backbone[1](
                    NestedTensor(source, mask)
                ).to(source.dtype)
                sources.append(source)
                masks.append(mask)
                positions.append(position)

    p4_spatial = sources[-2].detach()
    visual_p4 = (sources[-2] + positions[-2]).flatten(2).transpose(1, 2).detach()
    visual_p5 = (sources[-1] + positions[-1]).flatten(2).transpose(1, 2).detach()
    mask_p4 = masks[-2].flatten(1).detach()
    mask_p5 = masks[-1].flatten(1).detach()
    enhanced_text = enhancer(
        text_dict["encoded_text"].detach(),
        torch.logical_not(text_dict["text_token_mask"]),
        visual_p4,
        mask_p4,
        visual_p5,
        mask_p5,
    )
    detector_text = dict(text_dict)
    detector_text["encoded_text"] = enhanced_text

    transformer_output = model.transformer(
        sources,
        masks,
        None,
        positions,
        None,
        None,
        detector_text,
    )
    hidden_states, references = transformer_output[:2]

    box_outputs = []
    for reference, box_head, hidden_state in zip(
        references[:-1], model.bbox_embed, hidden_states
    ):
        box_outputs.append(
            (
                box_head(hidden_state) + inverse_sigmoid(reference)
            ).sigmoid()
        )
    box_outputs = torch.stack(box_outputs)
    class_outputs = torch.stack(
        [
            class_head(hidden_state, detector_text)
            for class_head, hidden_state in zip(
                model.class_embed, hidden_states
            )
        ]
    )
    logits = class_outputs[-1][0].max(dim=1)[0]
    boxes = box_outputs[-1][0]
    logits, indices = torch.topk(logits, 300)
    return boxes[indices], logits, enhanced_text, p4_spatial
