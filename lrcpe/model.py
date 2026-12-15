"""Checkpoint-compatible CoRA-OVD modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
from torchvision.ops import roi_align

class LowRankMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, rank, dropout=0.0, batch_first=False):
        super(LowRankMultiheadAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.rank = rank
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # Low-rank projection for Q, K, and V
        self.q_proj_low = nn.Linear(embed_dim, rank)
        self.q_proj_high = nn.Linear(rank, embed_dim)
        self.k_proj_low = nn.Linear(embed_dim, rank)
        self.k_proj_high = nn.Linear(rank, embed_dim)
        self.v_proj_low = nn.Linear(embed_dim, rank)
        self.v_proj_high = nn.Linear(rank, embed_dim)

        # Output projection
        self.out_proj_low = nn.Linear(embed_dim, rank)
        self.out_proj_high = nn.Linear(rank, embed_dim)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        if self.batch_first:
            # Swap batch and sequence dimensions if batch_first
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        
        # Low-rank transformation
        q = self.q_proj_high(self.q_proj_low(query))
        k = self.k_proj_high(self.k_proj_low(key))
        v = self.v_proj_high(self.v_proj_low(value))

        # Split into multiple heads
        q = q.view(q.size(0), q.size(1), self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(k.size(0), k.size(1), self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(v.size(0), v.size(1), self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask

        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)

        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(attn_output.size(0), -1, self.embed_dim)

        # Final output projection
        attn_output = self.out_proj_high(self.out_proj_low(attn_output))

        if self.batch_first:
            # Swap batch and sequence dimensions back
            attn_output = attn_output.transpose(0, 1)

        return attn_output

class LowRankTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=2048, rank=16, dropout=0.1, batch_first=False):
        super(LowRankTransformerDecoderLayer, self).__init__()
        self.batch_first = batch_first
        self.self_attn = LowRankMultiheadAttention(d_model, n_heads, rank, dropout=dropout, batch_first=batch_first)
        self.multihead_attn = LowRankMultiheadAttention(d_model, n_heads, rank, dropout=dropout, batch_first=batch_first)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

        # Layer norms and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        
        if self.batch_first:
            # Transpose the batch and sequence dimensions if batch_first
            tgt = tgt.transpose(0, 1)
            memory = memory.transpose(0, 1)

        # Self-attention on target with padding mask
        tgt2 = self.self_attn(tgt, tgt, tgt, key_padding_mask=tgt_key_padding_mask, attn_mask=tgt_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Multi-head attention with encoder memory and padding mask
        tgt2 = self.multihead_attn(tgt, memory, memory, key_padding_mask=memory_key_padding_mask, attn_mask=memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # Feedforward network
        tgt2 = self.ffn(tgt)
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        if self.batch_first:
            # Transpose back to batch-first format
            tgt = tgt.transpose(0, 1)

        return tgt

class PromptEnhancer(nn.Module):
    """Low-rank text self-attention and text-to-image cross-attention."""
    def __init__(self, rank_qkv=16, rank_ff=16):
        super().__init__()
        self.decoder = LowRankTransformerDecoderLayer(
            d_model=256,
            n_heads=8,
            d_ff=rank_ff,
            rank=rank_qkv,
            batch_first=True,
        )

    def forward(
        self,
        text_embed,
        text_mask,
        image_embed_p4,
        image_mask_p4,
        image_embed_p5,
        image_mask_p5,
    ):
        return self.decoder(
            text_embed,
            torch.cat([image_embed_p4, image_embed_p5], dim=1),
            tgt_key_padding_mask=text_mask,
            memory_key_padding_mask=torch.cat(
                [image_mask_p4, image_mask_p5], dim=1
            ),
        )


class ContrastiveProjection(nn.Module):
    """
    Hai linear projection độc lập cho text và image.
    Cả hai chiếu từ 256-dim về 128-dim rồi L2-normalize.
    Trainable, cùng optimizer với PromptEnhancer.
    """
    def __init__(self, d_in=256, d_out=128):
        super().__init__()
        self.text_proj  = nn.Linear(d_in, d_out, bias=True)
        self.image_proj = nn.Linear(d_in, d_out, bias=True)

    def project_text(self, x):
        """x: (..., 256) → (..., 128) normalized"""
        return F.normalize(self.text_proj(x), p=2, dim=-1)

    def project_image(self, x):
        """x: (..., 256) → (..., 128) normalized"""
        return F.normalize(self.image_proj(x), p=2, dim=-1)

def build_class_token_map(prompt, tokenizer):
    """
    Ánh xạ class_idx (thứ tự trong prompt) → vị trí token BERT.

    Ví dụ:
        prompt = "fish . jellyfish . shark ."
        → tokens: [CLS, fish, ., jelly, ##fish, ., shark, ., SEP]
        → {0: [1], 1: [3, 4], 2: [6]}

    Args:
        prompt:    chuỗi kiểu "class1 . class2 . class3 ."
        tokenizer: BERT tokenizer từ model

    Returns:
        dict {class_idx: [token_positions]}
    """
    prompt_classes = [c.strip() for c in prompt.split(' . ') if c.strip()]
    tokenized = tokenizer(prompt, return_tensors='pt')
    tokens = tokenizer.convert_ids_to_tokens(tokenized['input_ids'][0])

    result = {}
    search_start = 0
    for class_idx, class_name in enumerate(prompt_classes):
        class_toks = tokenizer.tokenize(class_name)
        n = len(class_toks)
        for j in range(search_start, len(tokens) - n + 1):
            if tokens[j:j + n] == class_toks:
                result[class_idx] = list(range(j, j + n))
                search_start = j + n
                break
    return result

def compute_contrastive_loss(
    enhanced_texts,
    srcs_p4_spatial,
    srcs_hws,
    targets,
    class_token_map,
    cat_id_to_class_idx,
    proj,
    tau=0.07,
):
    """
    Per-class InfoNCE:
      text_anchor_c  = proj.project_text(mean(enhanced_text[token_positions_c]))
      pos_c          = proj.project_image(mean(RoIAlign(P4, boxes_of_class_c)))
      neg_c          = proj.project_image(mean(RoIAlign(P4, boxes_other_classes)))
                       fallback: background patches nếu chỉ có 1 class trong ảnh
      loss_c         = -dot(text_c, pos_c)/τ + log(exp(dot/τ pos) + exp(dot/τ neg))

    Args:
        enhanced_texts:      list[B] of (1, L, 256) — PromptEnhancer output
        srcs_p4_spatial:     list[B] of (1, 256, H, W) — P4 feature map spatial
        srcs_hws:            list[B] of (H, W)
        targets:             list[B] dicts có 'boxes' (N,4) cx,cy,w,h normalized
                             và 'real_labels' (N,) tensor category_id thật
        class_token_map:     {class_idx: [token_positions]}
        cat_id_to_class_idx: {category_id (int): class_idx (int)}
        proj:                ContrastiveProjection instance
        tau:                 temperature (default 0.07)

    Returns:
        scalar loss tensor
    """
    losses = []

    for b in range(len(enhanced_texts)):
        boxes  = targets[b]['boxes']        # (N, 4) normalized cx,cy,w,h
        labels = targets[b]['real_labels']  # (N,) int category_id
        if len(boxes) == 0:
            continue

        feat_map = srcs_p4_spatial[b]   # (1, 256, H, W)
        H, W = srcs_hws[b]

        # Chuyển boxes: normalized cx,cy,w,h → absolute x1,y1,x2,y2 trong feature space
        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - bw / 2) * W
        y1 = (cy - bh / 2) * H
        x2 = (cx + bw / 2) * W
        y2 = (cy + bh / 2) * H
        abs_boxes = torch.stack([x1, y1, x2, y2], dim=1)  # (N, 4)

        # RoIAlign tất cả boxes cùng lúc → (N, 256, 1, 1) → (N, 256)
        batch_idx = torch.zeros(len(boxes), 1, device=boxes.device)
        roi_input = torch.cat([batch_idx, abs_boxes], dim=1)  # (N, 5)
        roi_feats = roi_align(
            feat_map, roi_input,
            output_size=(1, 1), spatial_scale=1.0, sampling_ratio=-1
        ).squeeze(-1).squeeze(-1)  # (N, 256)

        # Gom boxes theo class
        class_to_idxs = {}
        for i, cat_id in enumerate(labels.tolist()):
            cls_idx = cat_id_to_class_idx.get(int(cat_id))
            if cls_idx is None:
                continue
            class_to_idxs.setdefault(cls_idx, []).append(i)

        if not class_to_idxs:
            continue

        all_idxs = list(range(len(boxes)))

        for cls_idx, pos_idxs in class_to_idxs.items():
            if cls_idx not in class_token_map:
                continue

            token_positions = class_token_map[cls_idx]

            # Text anchor: mean tokens của class → project → normalize
            tok_feats = enhanced_texts[b][0, token_positions, :]  # (n_tok, 256)
            text_feat = proj.project_text(tok_feats.mean(0))       # (128,)

            # Positive: RoI mean của class này
            pos_roi  = roi_feats[pos_idxs]                          # (n_pos, 256)
            pos_feat = proj.project_image(pos_roi.mean(0))          # (128,)

            # Negative: boxes class khác hoặc background
            neg_idxs = [i for i in all_idxs if i not in pos_idxs]
            if len(neg_idxs) > 0:
                neg_roi  = roi_feats[neg_idxs]
                neg_feat = proj.project_image(neg_roi.mean(0))
            else:
                # Fallback: background patches ngoài tất cả GT boxes
                neg_feat = _sample_background(feat_map, abs_boxes, H, W, proj)
                if neg_feat is None:
                    continue

            sim_pos = (text_feat * pos_feat).sum() / tau
            sim_neg = (text_feat * neg_feat).sum() / tau
            loss = -sim_pos + torch.log(torch.exp(sim_pos) + torch.exp(sim_neg))
            losses.append(loss)

    if not losses:
        return torch.tensor(0.0, device=enhanced_texts[0].device, requires_grad=True)
    return torch.stack(losses).mean()

def _sample_background(feat_map, abs_boxes, H, W, proj, n=16):
    """
    Lấy trung bình đặc trưng của n patches ngẫu nhiên nằm ngoài tất cả GT boxes.
    Dùng làm negative khi chỉ có 1 class trong ảnh.
    """
    device = feat_map.device
    ys = torch.arange(H, device=device).float() + 0.5
    xs = torch.arange(W, device=device).float() + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    cy_grid = grid_y.reshape(-1)  # (H*W,)
    cx_grid = grid_x.reshape(-1)  # (H*W,)

    # Mask: True = background (ngoài tất cả boxes)
    bg_mask = torch.ones(H * W, dtype=torch.bool, device=device)
    for box in abs_boxes:
        x1, y1, x2, y2 = box
        in_box = (cx_grid >= x1) & (cx_grid <= x2) & (cy_grid >= y1) & (cy_grid <= y2)
        bg_mask = bg_mask & ~in_box

    bg_idxs = bg_mask.nonzero(as_tuple=False).squeeze(1)
    if len(bg_idxs) == 0:
        return None

    sample_n = min(n, len(bg_idxs))
    sample_idxs = bg_idxs[torch.randperm(len(bg_idxs), device=device)[:sample_n]]

    # Lấy đặc trưng tại các vị trí grid đó
    flat_feat = feat_map[0].reshape(256, -1).T  # (H*W, 256)
    bg_feats  = flat_feat[sample_idxs]           # (n, 256)
    return proj.project_image(bg_feats.mean(0))
