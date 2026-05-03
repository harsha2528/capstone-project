import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        return x + self.pe[:, :T]


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int = 768, hidden_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = self.norm(x + residual)
        return x


class LocalSelfAttention(nn.Module):
    def __init__(self, d_model: int = 768, num_heads: int = 2, window_size: int = 10, dropout: float = 0.1):
        super().__init__()
        self.window_size = window_size
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        out = torch.zeros_like(x)

        key_padding_mask_full = None
        if mask is not None:
            # mask already means: True = pad, False = valid
            key_padding_mask_full = mask

        half = self.window_size // 2

        for t in range(T):
            start = max(0, t - half)
            end = min(T, t + half + 1)

            q = x[:, t:t + 1, :]
            k = x[:, start:end, :]
            v = x[:, start:end, :]

            local_kpm = None
            if key_padding_mask_full is not None:
                local_kpm = key_padding_mask_full[:, start:end]

                all_pad = local_kpm.all(dim=1)
                if all_pad.any():
                    local_kpm = local_kpm.clone()
                    local_kpm[all_pad, 0] = False

            y, _ = self.attn(
                query=q,
                key=k,
                value=v,
                key_padding_mask=local_kpm,
                need_weights=False
            )
            out[:, t:t + 1, :] = y

        out = self.dropout(out)
        out = self.norm(x + out)
        return out


class GlobalSelfAttention(nn.Module):
    def __init__(self, d_model: int = 768, num_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        key_padding_mask = None
        if mask is not None:
            # mask already means: True = pad, False = valid
            key_padding_mask = mask

            all_pad = key_padding_mask.all(dim=1)
            if all_pad.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_pad, 0] = False

        y, _ = self.attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        y = self.dropout(y)
        y = self.norm(x + y)
        return y


class ImportanceHead(nn.Module):
    def __init__(self, d_model: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HTAN(nn.Module):
    def __init__(
        self,
        input_dim: int = 768,
        d_model: int = 768,
        num_heads: int = 2,
        window_size: int = 10,
        dropout: float = 0.1,
        use_local: bool = True,
        use_global: bool = True,
    ):
        super().__init__()

        assert use_local or use_global, "At least one of use_local/use_global must be True."

        self.use_local = use_local
        self.use_global = use_global

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )

        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model)

        if self.use_local:
            self.local_attn = LocalSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                window_size=window_size,
                dropout=dropout
            )

        if self.use_global:
            self.global_attn = GlobalSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout
            )

        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.post_fusion_ffn = FeedForwardBlock(
            d_model=d_model,
            hidden_dim=2048,
            dropout=dropout
        )
        self.head = ImportanceHead(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.input_proj(x)

        if self.use_local and self.use_global:
            x_local = self.local_attn(x, mask=mask)

            x_global_in = self.pos_enc(x)
            x_global = self.global_attn(x_global_in, mask=mask)

            a = torch.sigmoid(self.alpha)
            fused = a * x_local + (1.0 - a) * x_global

        elif self.use_local:
            fused = self.local_attn(x, mask=mask)

        else:
            x_global_in = self.pos_enc(x)
            fused = self.global_attn(x_global_in, mask=mask)

        fused = self.post_fusion_ffn(fused)
        logits = self.head(fused)

        if mask is not None:
            # zero out padded positions
            logits = logits.masked_fill(mask, 0.0)

        return logits