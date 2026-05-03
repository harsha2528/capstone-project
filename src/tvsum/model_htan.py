
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        # x: (B,T,D)
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)


class LocalWindowAttention(nn.Module):
    """
    Applies self-attention within sliding windows (non-overlapping blocks for simplicity).
    Window size = W.
    """
    def __init__(self, d_model=768, num_heads=2, dropout=0.1, window_size=10):
        super().__init__()
        self.window_size = window_size
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        B, T, D = x.shape
        W = self.window_size
        out = torch.zeros_like(x)

        for start in range(0, T, W):
            end = min(start + W, T)
            chunk = x[:, start:end, :]  # (B,w,D)

            if key_padding_mask is not None:
                chunk_mask = key_padding_mask[:, start:end]  # (B,w) True=pad
            else:
                chunk_mask = None

            # If some batch elements are fully padded in this window, skip MHA for them
            if chunk_mask is not None:
                all_pad = chunk_mask.all(dim=1)  # (B,)
                if all_pad.any():
                    out_chunk = chunk.clone()
                    idx = (~all_pad).nonzero(as_tuple=False).squeeze(1)

                    if idx.numel() > 0:
                        attn_out, _ = self.mha(
                            chunk[idx], chunk[idx], chunk[idx],
                            key_padding_mask=chunk_mask[idx],
                            need_weights=False
                        )
                        out_chunk[idx] = self.norm(chunk[idx] + self.drop(attn_out))

                    out[:, start:end, :] = out_chunk
                    continue

            attn_out, _ = self.mha(
                chunk, chunk, chunk,
                key_padding_mask=chunk_mask,
                need_weights=False
            )

            out[:, start:end, :] = self.norm(chunk + self.drop(attn_out))

        return out


class GlobalAttention(nn.Module):
    def __init__(self, d_model=768, num_heads=2, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        if key_padding_mask is not None:
            all_pad = key_padding_mask.all(dim=1)  # (B,)
            if all_pad.any():
                out = x.clone()
                idx = (~all_pad).nonzero(as_tuple=False).squeeze(1)

                if idx.numel() > 0:
                    attn_out, _ = self.mha(
                        x[idx], x[idx], x[idx],
                        key_padding_mask=key_padding_mask[idx],
                        need_weights=False
                    )
                    out[idx] = self.norm(x[idx] + self.drop(attn_out))

                return out

        attn_out, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        return self.norm(x + self.drop(attn_out))


class HTAN(nn.Module):
    def __init__(self, d_model=768,input_dim=None, num_heads=2, dropout=0.1, window_size=10,max_len=5000,use_local=True,use_global=True):
        super().__init__()

        self.use_local = use_local
        self.use_global = use_global

        if input_dim is None:
            input_dim = d_model

        self.input_proj = nn.Identity() if input_dim == d_model else nn.Linear(input_dim, d_model)

        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        self.local = LocalWindowAttention(d_model, num_heads, dropout, window_size)
        self.global_attn = GlobalAttention(d_model, num_heads, dropout)

        # learnable fusion weights
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # importance head: 768 -> 256 -> 1
        self.head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, x, key_padding_mask=None):
        x = self.input_proj(x)
        # x: (B,T,768)
        x = self.pos(x)

        x_local = None
        x_global = None

        if self.use_local:
            x_local = self.local(x, key_padding_mask=key_padding_mask)
        
        if self.use_global:
            x_global = self.global_attn(x, key_padding_mask=key_padding_mask)

        if self.use_local and self.use_global:
          a = torch.clamp(self.alpha, 0.0, 1.0)
          fused = a * x_local + (1.0 - a) * x_global

        elif self.use_local:
            fused = x_local
        elif self.use_global:
            fused = x_global
        else:
            fused = x      

        return self.head(fused).squeeze(-1)  # (B,T)
