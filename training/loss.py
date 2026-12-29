"""Multi-task loss for Stage 1 MERT training.

Combines:
* Cross-Entropy over 5 rig classification heads (label smoothing)
* Masked Smooth L1 / Huber over the 22-slot knob vector (active slots only)
* InfoNCE contrastive loss over per-stream embeddings

Total: L = w_ce * L_ce + w_reg * L_reg + w_con * L_con
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as train_config
from .model import contrastive_loss


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        w_ce: float = train_config.W_CE,
        w_reg: float = train_config.W_REG,
        w_con: float = train_config.W_CON,
        label_smoothing: float = train_config.LABEL_SMOOTHING,
        temperature: float = train_config.INFO_NCE_TEMP,
        huber_delta: float = train_config.HUBER_DELTA,
        ignore_index: int = train_config.IGNORE_INDEX,
    ):
        super().__init__()
        self.w_ce = w_ce
        self.w_reg = w_reg
        self.w_con = w_con
        self.label_smoothing = label_smoothing
        self.temperature = temperature
        self.huber_delta = huber_delta
        self.ignore_index = ignore_index

    def ce_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(
            logits[valid],
            targets[valid],
            label_smoothing=self.label_smoothing,
        )

    def rig_loss(self, logits: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        first_logits = next(iter(logits.values()))
        total = first_logits.sum() * 0.0
        n = 0
        for key in logits:
            valid = targets[key] != self.ignore_index
            if valid.any():
                total = total + F.cross_entropy(
                    logits[key][valid],
                    targets[key][valid],
                    label_smoothing=self.label_smoothing,
                )
                n += 1
        return total / max(n, 1)

    def slot_loss(self, pred_slots: torch.Tensor, target_slots: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        """Masked Huber loss over active slots only."""
        loss = F.huber_loss(pred_slots, target_slots, delta=self.huber_delta, reduction="none")
        # loss: (B, 24); mask: (B, 24)
        masked = loss * active_mask
        denom = active_mask.sum().clamp(min=1.0)
        return masked.sum() / denom

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        pred_slots: torch.Tensor,
        targets: Dict[str, torch.Tensor],
        target_slots: torch.Tensor,
        active_mask: torch.Tensor,
        emb_a: Optional[torch.Tensor] = None,
        emb_b: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute all loss terms and return a dict with 'loss' plus components."""
        loss_ce = self.rig_loss(logits, targets)
        loss_reg = self.slot_loss(pred_slots, target_slots, active_mask)
        loss_con = contrastive_loss(emb_a, emb_b, temperature=self.temperature) if (emb_a is not None and emb_b is not None) else torch.tensor(0.0, device=pred_slots.device)

        total = self.w_ce * loss_ce + self.w_reg * loss_reg + self.w_con * loss_con

        return {
            "loss": total,
            "loss_ce": loss_ce.detach(),
            "loss_reg": loss_reg.detach(),
            "loss_con": loss_con.detach() if torch.is_tensor(loss_con) else loss_con,
        }
