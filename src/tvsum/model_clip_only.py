from typing import Optional

import torch
import torch.nn as nn


class ClipOnlyModel(nn.Module):
    """
    CLIP-only baseline:
    - no local attention
    - no global attention
    - no temporal modeling
    - each frame scored independently
    """

    def __init__(self, input_dim: int = 768, d_model: int = 768, dropout: float = 0.1):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )

        self.head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, T, 768)
        mask: (B, T) with True = valid, False = padded
        """
        x = self.input_proj(x)          # (B, T, D)
        logits = self.head(x).squeeze(-1)   # (B, T)

        if mask is not None:
            logits = logits.masked_fill(~mask, 0.0)

        return logits