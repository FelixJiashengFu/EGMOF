from __future__ import annotations

import math

import torch
from torch import nn


class EmbeddingWithPositionalEncoding(nn.Module):
    """Linear descriptor projection with sinusoidal positional encoding."""

    def __init__(
        self,
        hid_dim: int,
        dropout: float = 0.1,
        max_len: int = 512,
        batch_first: bool = True,
    ) -> None:
        """Initialize embedding and positional encoding buffers.

        Args:
            hid_dim: Embedding dimension.
            dropout: Dropout rate.
            max_len: Maximum sequence length.
            batch_first: Whether input has shape ``[batch, seq, embed]``.
        """
        super().__init__()
        self.batch_first = batch_first
        self.hid_dim = hid_dim
        self.dropout = nn.Dropout(p=dropout) if hid_dim > 1 else None
        self.embedding = nn.Linear(1, hid_dim) if hid_dim > 1 else None

        if hid_dim > 1:
            position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.linspace(0, -math.log(10000.0), hid_dim // 2))
            pe = torch.cat(
                [torch.sin(position * div_term), torch.cos(position * div_term)], dim=1
            )
            pe = pe.unsqueeze(1)  # Shape: [max_len, 1, hid_dim]
            self.register_buffer("pe", pe)
        else:
            self.pe = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input features and add sinusoidal positional encoding."""
        if self.embedding is not None:
            x = self.embedding(x)

        if self.pe is not None:
            seq_len = x.shape[1] if self.batch_first else x.shape[0]
            assert seq_len <= self.pe.shape[0], (
                f"Sequence length {seq_len} exceeds max_len {self.pe.shape[0]}"
            )
            if self.batch_first:
                x = x + self.pe[:seq_len].transpose(0, 1)
            else:
                x = x + self.pe[:seq_len]

        return self.dropout(x) if self.dropout is not None else x


class Encoder(nn.Module):
    """Transformer encoder for descriptor sequences."""

    def __init__(self, config: dict) -> None:
        """Initialize Transformer encoder layers from config.

        Args:
            config: Configuration dictionary with ``hid_dim``, ``num_heads``,
                ``ff_dim``, ``dropout``, and ``num_layers``.
        """
        super().__init__()
        self.hid_dim = config["hid_dim"]
        self.num_heads = config.get("num_heads", 8)
        self.ff_dim = config.get("ff_dim", self.hid_dim * 4)
        self.dropout = config.get("dropout", 0.1)
        self.num_layers = config.get("num_layers", 3)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hid_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode descriptor embeddings ``[batch, seq_len, hid_dim]``."""
        return self.encoder(x, mask=mask)


class TokenEmbedding(nn.Module):
    """Token ID embedding layer."""

    def __init__(self, total_vocab_size: int, hid_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(total_vocab_size, hid_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed token IDs ``[B, T]`` to ``[B, T, hid_dim]``."""
        return self.embedding(tokens)


class PositionalEncodingOnly(nn.Module):
    """Sinusoidal positional encoding added to token embeddings."""

    def __init__(self, hid_dim: int, dropout: float = 0.1, max_len: int = 512) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, hid_dim, 2) * (-math.log(10000.0) / hid_dim)
        )
        pe = torch.zeros(max_len, hid_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, hid_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding and apply dropout."""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    """Wrapper around ``nn.TransformerDecoder`` with batch-first layers."""

    def __init__(
        self,
        hid_dim: int,
        num_layers: int = 3,
        num_heads: int = 8,
        ff_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        ff_dim = ff_dim or hid_dim * 4
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hid_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Transformer decoder over target embeddings and encoder memory."""
        return self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
