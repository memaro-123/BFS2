"""Dual-stream MERT model for Stage 1 training.

Loads ``m-a-p/MERT-v1-95M``, freezes the bottom ~70% of encoder layers plus
the feature extractor, and attaches multi-task heads:

* 5 classification heads (amp, drive, mod, delay, reverb) -> Cross-Entropy
* 1 regression head (22-slot knob vector) -> Masked Smooth L1 / Huber
* 1 contrastive projection head (128-dim) -> InfoNCE

Both streams (full mix + guitar stem) run through the shared backbone;
embeddings are concatenated before the task heads. The contrastive head
operates on per-stream embeddings so same-rig/different-DI pairs pull together.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from . import config as train_config


class DualStreamMERT(nn.Module):
    """Dual-stream MERT with multi-task heads."""

    def __init__(
        self,
        backbone_name: str = train_config.BACKBONE,
        frozen_ratio: float = train_config.FROZEN_LAYERS_RATIO,
        classifier_dim: int = train_config.CLASSIFIER_DIM,
        regressor_dim: int = train_config.REGRESSOR_DIM,
        contrastive_dim: int = train_config.CONTRASTIVE_DIM,
        num_classes: Optional[Dict[str, int]] = None,
        gradient_checkpointing: bool = train_config.GRADIENT_CHECKPOINTING,
    ):
        super().__init__()
        if num_classes is None:
            num_classes = {k: len(v) for k, v in train_config.rig_label_maps().items()}

        self.backbone = AutoModel.from_pretrained(backbone_name, trust_remote_code=True)
        hidden_size = self.backbone.config.hidden_size

        # ---- freeze feature extractor ----
        if hasattr(self.backbone, "feature_extractor"):
            for p in self.backbone.feature_extractor.parameters():
                p.requires_grad = False

        # ---- freeze bottom ~70% of encoder layers ----
        encoder_layers = self._get_encoder_layers()
        num_layers = len(encoder_layers)
        n_frozen = int(num_layers * frozen_ratio)
        for i in range(n_frozen):
            for p in encoder_layers[i].parameters():
                p.requires_grad = False

        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

        # ---- heads ----
        combined_dim = hidden_size * 2  # concat of stream A + stream B embeddings

        self.amp_head = nn.Linear(combined_dim, num_classes["amp"])
        self.drive_head = nn.Linear(combined_dim, num_classes["drive"])
        self.mod_head = nn.Linear(combined_dim, num_classes["mod"])
        self.delay_head = nn.Linear(combined_dim, num_classes["delay"])
        self.reverb_head = nn.Linear(combined_dim, num_classes["reverb"])

        self.slot_head = nn.Sequential(
            nn.Linear(combined_dim, regressor_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(regressor_dim, train_config.NUM_SLOTS),
            nn.Sigmoid(),
        )

        # Contrastive projection heads (per-stream)
        self.contrastive_a = nn.Sequential(
            nn.Linear(hidden_size, contrastive_dim),
            nn.ReLU(),
            nn.Linear(contrastive_dim, contrastive_dim),
        )
        self.contrastive_b = nn.Sequential(
            nn.Linear(hidden_size, contrastive_dim),
            nn.ReLU(),
            nn.Linear(contrastive_dim, contrastive_dim),
        )

        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self._print_trainable_params()

    def _get_encoder_layers(self) -> nn.ModuleList:
        """Return the encoder layer ModuleList, handling model variants."""
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layers"):
            return self.backbone.encoder.layers
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            return self.backbone.encoder.layer
        raise AttributeError("Could not locate encoder.layers in MERT backbone")

    def _encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Run waveform through backbone and mean-pool to a single embedding.

        Args:
            waveform: (B, T) float32 in [-1, 1], 16 kHz.
        Returns:
            (B, hidden_size) float32 embedding.
        """
        outputs = self.backbone(waveform, output_attentions=False)
        hidden = outputs.last_hidden_state  # (B, T', hidden)
        # Mean pool over time
        emb = hidden.mean(dim=1)
        return emb

    def forward(
        self,
        audio_a: torch.Tensor,
        audio_b: torch.Tensor,
        return_embeddings: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Dual-stream forward pass.

        Args:
            audio_a: (B, T) Stream A full mix.
            audio_b: (B, T) Stream B guitar stem.
            return_embeddings: also return per-stream embeddings for contrastive loss.
        """
        emb_a = self._encode(audio_a)  # (B, hidden)
        emb_b = self._encode(audio_b)  # (B, hidden)
        combined = torch.cat([emb_a, emb_b], dim=-1)  # (B, 2*hidden)

        logits = {
            "amp": self.amp_head(combined),
            "drive": self.drive_head(combined),
            "mod": self.mod_head(combined),
            "delay": self.delay_head(combined),
            "reverb": self.reverb_head(combined),
        }
        slots = self.slot_head(combined)  # (B, 24), sigmoided [0,1]

        out = {"logits": logits, "slots": slots}
        if return_embeddings:
            out["emb_a"] = self.contrastive_a(emb_a)
            out["emb_b"] = self.contrastive_b(emb_b)
        return out

    def _print_trainable_params(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[MERT] trainable={trainable:,} / total={total:,} "
            f"({100.0 * trainable / max(total, 1):.2f}%)"
        )


def contrastive_loss(emb_a: torch.Tensor, emb_b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """InfoNCE contrastive loss between two embedding sets.

    Treats (emb_a[i], emb_b[i]) as positive pairs and all cross-batch combos
    as negatives. Symmetric (a->b and b->a).
    """
    emb_a = F.normalize(emb_a, dim=-1)
    emb_b = F.normalize(emb_b, dim=-1)
    logits = torch.matmul(emb_a, emb_b.T) / temperature  # (B, B)
    labels = torch.arange(emb_a.size(0), device=emb_a.device)
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.T, labels)
    return (loss_a + loss_b) / 2.0
