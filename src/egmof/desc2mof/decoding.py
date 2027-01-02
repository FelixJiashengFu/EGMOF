from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .dataset import MOF_ENCODE_DICT
from .layers import (
    EmbeddingWithPositionalEncoding,
    PositionalEncodingOnly,
    TokenEmbedding,
    TransformerDecoder,
)


def gnmt_length_penalty(lengths: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute GNMT length penalty ``((5 + L) / 6) ** alpha``."""
    return ((5.0 + lengths.float()) / 6.0).pow(alpha)


def build_causal_mask(max_len: int, device: torch.device) -> torch.Tensor:
    """Build float32 upper-triangular causal mask with ``-inf`` above diagonal."""
    return torch.triu(
        torch.full(
            (max_len, max_len),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        ),
        diagonal=1,
    )


def expand_memory_for_beams(
    memory: torch.Tensor,
    beam_size: int,
    memory_key_padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Expand encoder memory and optional padding mask across beam dimension."""
    bsz, src_len, hid_dim = memory.shape
    flat_n = bsz * beam_size
    mem_flat = (
        memory.unsqueeze(1)
        .expand(bsz, beam_size, src_len, hid_dim)
        .reshape(flat_n, src_len, hid_dim)
    )
    mem_pad_mask_flat = None
    if memory_key_padding_mask is not None:
        mem_pad_mask_flat = (
            memory_key_padding_mask.unsqueeze(1)
            .expand(bsz, beam_size, memory_key_padding_mask.size(1))
            .reshape(flat_n, memory_key_padding_mask.size(1))
        )
    return mem_flat, mem_pad_mask_flat


def pad_or_truncate_sequences(
    seqs: torch.Tensor,
    max_token_len: int,
    pad_token: int,
) -> torch.Tensor:
    """Right-pad or truncate token sequences along the last dimension."""
    cur_len = seqs.size(-1)
    if cur_len < max_token_len:
        pad_len = max_token_len - cur_len
        pad_tensor = torch.full(
            seqs.shape[:-1] + (pad_len,),
            pad_token,
            dtype=torch.long,
            device=seqs.device,
        )
        return torch.cat([seqs, pad_tensor], dim=-1)
    return seqs[..., :max_token_len]


class Decoder(nn.Module):
    """Transformer decoder for Seq2Seq MOF generation.

    Supports teacher-forced forward passes, greedy/sampling decoding, and
    beam search with optional GNMT length penalty.
    """

    def __init__(
        self,
        config: dict,
        encoder: nn.Module,
        hid_dim: int,
        total_vocab_size: int,
        pad_token: int,
        sos_token: int,
        eos_token: int,
        sep_token: int,
        decoder_layers: int = 3,
        num_heads: int = 8,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.pos_encoder = EmbeddingWithPositionalEncoding(hid_dim, max_len=max_len)

        self.token_embedding = TokenEmbedding(total_vocab_size, hid_dim)
        self.pos_decoder = PositionalEncodingOnly(hid_dim)
        self.max_token_len = config.get("max_token_len", self.pos_decoder.pe.shape[1])
        self.decoder = TransformerDecoder(
            hid_dim, num_layers=decoder_layers, num_heads=num_heads
        )
        self.output_head = nn.Linear(hid_dim, total_vocab_size)

        self.encode_dict = MOF_ENCODE_DICT
        self.hid_dim = hid_dim
        self.total_vocab_size = total_vocab_size
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.sep_token = sep_token

        self.topo_size = config["topo_size"]
        self.cn_size = config["cn_size"]
        self.metal_node_size = config["metal_node_size"]
        self.metal_edge_size = config["metal_edge_size"]
        self.selfies_size = config["selfies_size"]

        special_size = 4
        self.topo_start = special_size
        self.topo_end = self.topo_start + self.topo_size
        self.node_start = self.topo_end
        self.node_end = self.node_start + self.metal_node_size
        self.edge_start = self.node_end
        self.edge_end = self.edge_start + self.metal_edge_size
        self.selfies_start = self.edge_end
        self.selfies_end = self.selfies_start + self.selfies_size
        self.cn_start = self.selfies_end
        self.cn_end = self.cn_start + self.cn_size

        self.id2token = {v: k for k, v in self.encode_dict.items()}
        self.topo_ids = torch.arange(self.topo_start, self.topo_end)
        self.selfies_ids = torch.arange(self.selfies_start, self.selfies_end)
        self.lr_id = self.encode_dict["[Lr]"]
        self.cn_ids = torch.arange(self.cn_start, self.cn_end)

    def get_decoder_output(
        self, desc: torch.Tensor, target_input: torch.Tensor
    ) -> torch.Tensor:
        """Return raw decoder hidden states ``[B, T_len, hid_dim]``."""
        x = self.pos_encoder(desc)
        memory = self.encoder(x)

        tgt_embed = self.token_embedding(target_input)
        tgt_embed = self.pos_decoder(tgt_embed)

        seq_len = target_input.size(1)
        tgt_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=desc.device, dtype=torch.bool),
            diagonal=1,
        )
        tgt_key_padding_mask = target_input == self.pad_token

        return self.decoder(
            tgt_embed,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

    def forward(
        self, desc: torch.Tensor, target_input: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning logits ``[B, T_len, V]``."""
        decoder_output = self.get_decoder_output(desc, target_input)
        return self.output_head(decoder_output)

    def _sample_next_token(
        self, logits: torch.Tensor, temperature: float
    ) -> torch.Tensor:
        """Select next token greedily when ``temperature == 1.0`` or via multinomial sampling."""
        if temperature == 1.0:
            return torch.argmax(logits, dim=-1)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(1)

    def generate(
        self,
        desc: torch.Tensor,
        pad_token: int,
        eos_token: int,
        max_token_len: int = 512,
        temperature: float = 1,
    ) -> torch.Tensor:
        """Greedy (``temperature=1.0``) or sampling autoregressive generation."""
        self.eval()
        bsz = desc.size(0)
        device = desc.device

        memory = self.encoder(self.pos_encoder(desc))
        generated = torch.full((bsz, 1), self.sos_token, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_token_len):
            tgt_embed = self.pos_decoder(self.token_embedding(generated))
            cur_len = generated.size(1)
            tgt_mask = torch.triu(
                torch.ones(cur_len, cur_len, device=device, dtype=torch.bool),
                diagonal=1,
            )
            tgt_key_padding_mask = generated == pad_token

            decoder_output = self.decoder(
                tgt_embed,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
            logits = self.output_head(decoder_output[:, -1])
            next_token = self._sample_next_token(logits, temperature)
            next_token[finished] = pad_token
            finished |= next_token == eos_token

            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            if finished.all():
                break

        return pad_or_truncate_sequences(generated[:, 1:], max_token_len, pad_token)

    def generate_with_hidden(
        self,
        desc: torch.Tensor,
        pad_token: int,
        eos_token: int,
        max_token_len: int = 512,
        temperature: float = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive generation returning both token IDs and decoder hidden states."""
        self.eval()
        bsz = desc.size(0)
        device = desc.device

        memory = self.encoder(self.pos_encoder(desc))
        generated = torch.full((bsz, 1), self.sos_token, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        all_decoder_outputs: list[torch.Tensor] = []

        for _ in range(max_token_len):
            tgt_embed = self.pos_decoder(self.token_embedding(generated))
            cur_len = generated.size(1)
            tgt_mask = torch.triu(
                torch.ones(cur_len, cur_len, device=device, dtype=torch.bool),
                diagonal=1,
            )
            tgt_key_padding_mask = generated == pad_token

            decoder_output = self.decoder(
                tgt_embed,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
            all_decoder_outputs.append(decoder_output[:, -1:, :])

            logits = self.output_head(decoder_output[:, -1])
            next_token = self._sample_next_token(logits, temperature)
            next_token[finished] = pad_token
            finished |= next_token == eos_token

            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

        decoder_hidden = torch.cat(all_decoder_outputs, dim=1)
        return generated[:, 1:], decoder_hidden

    def _decode_next_logits(
        self,
        seq_flat: torch.Tensor,
        mem_flat: torch.Tensor,
        full_tgt_mask: torch.Tensor,
        mem_pad_mask_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute next-token logits at the last non-PAD index for each beam."""
        t_cur = seq_flat.size(1)
        tgt = self.token_embedding(seq_flat)
        pos_emb = self.pos_decoder.pe[:, :t_cur, :].to(
            device=tgt.device, dtype=tgt.dtype
        )
        tgt = self.pos_decoder.dropout(tgt + pos_emb)

        decoder_kwargs: dict[str, torch.Tensor] = {
            "tgt_mask": full_tgt_mask[:t_cur, :t_cur],
            "tgt_key_padding_mask": seq_flat == self.pad_token,
        }
        if mem_pad_mask_flat is not None:
            decoder_kwargs["memory_key_padding_mask"] = mem_pad_mask_flat

        out = self.decoder(tgt, mem_flat, **decoder_kwargs)
        valid_mask = seq_flat != self.pad_token
        lengths = valid_mask.long().sum(dim=1)
        last_valid_idx = (lengths - 1).clamp_min(0)
        last_out = out[
            torch.arange(seq_flat.size(0), device=seq_flat.device), last_valid_idx
        ]
        return self.output_head(last_out)

    def _beam_search_step(
        self,
        seqs: torch.Tensor,
        scores_raw: torch.Tensor,
        lengths: torch.Tensor,
        memory: torch.Tensor,
        full_tgt_mask: torch.Tensor,
        beam_width: int,
        temperature: float,
        use_gnmt_length_penalty: bool,
        length_penalty_alpha: float,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one beam search expansion step with EOS locking and optional GNMT penalty."""
        bsz, beam, t_cur = seqs.shape
        vocab_size = self.total_vocab_size
        seq_flat = seqs.reshape(bsz * beam, t_cur)
        mem_flat, mem_pad_mask_flat = expand_memory_for_beams(
            memory, beam, memory_key_padding_mask
        )

        logits = self._decode_next_logits(
            seq_flat, mem_flat, full_tgt_mask, mem_pad_mask_flat
        )

        last_tok = seq_flat[:, -1]
        is_done = last_tok == self.eos_token
        if is_done.any():
            logits[is_done, :] = -float("inf")
            logits[is_done, self.eos_token] = 0.0

        logp = torch.log_softmax(logits / temperature, dim=-1).view(
            bsz, beam, vocab_size
        )
        cand_scores_raw = scores_raw.unsqueeze(-1) + logp

        lengths_exp = lengths.unsqueeze(-1).expand(bsz, beam, vocab_size)
        inc = torch.ones_like(lengths_exp)
        if is_done.any():
            done3 = is_done.view(bsz, beam, 1).expand(bsz, beam, vocab_size)
            inc = torch.where(done3, torch.zeros_like(inc), inc)
        cand_lengths = lengths_exp + inc

        if use_gnmt_length_penalty:
            cand_scores_select = cand_scores_raw / gnmt_length_penalty(
                cand_lengths, length_penalty_alpha
            )
        else:
            cand_scores_select = cand_scores_raw

        _, topk_idx = torch.topk(cand_scores_select.view(bsz, -1), beam_width, dim=-1)
        beam_idx = topk_idx // vocab_size
        tok_idx = topk_idx % vocab_size

        new_seqs = seqs.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, t_cur))
        new_seqs = torch.cat([new_seqs, tok_idx.unsqueeze(-1)], dim=-1)
        new_scores_raw = cand_scores_raw.view(bsz, -1).gather(1, topk_idx)
        new_lengths = cand_lengths.view(bsz, -1).gather(1, topk_idx)
        return new_seqs, new_scores_raw, new_lengths

    @torch.no_grad()
    def generate_beam(
        self,
        desc: torch.Tensor,
        beam_width: int = 5,
        temperature: float = 1.0,
        max_token_len: int | None = None,
        use_gnmt_length_penalty: bool = False,
        length_penalty_alpha: float = 0.6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate top-k MOF token sequences using beam search.

        Args:
            desc: Descriptor tensor of shape ``[B, D, 1]``.
            beam_width: Number of beams to keep per sample.
            temperature: Softmax temperature divisor applied to logits.
            max_token_len: Maximum number of generated tokens (excluding ``[SOS]``).
            use_gnmt_length_penalty: Whether to rank beams by GNMT length-penalized score.
            length_penalty_alpha: Exponent for GNMT length penalty.

        Returns:
            Tuple of ``(final_seqs, scores_raw, final_scores, lengths)``.
        """
        self.eval()
        device = desc.device
        bsz = desc.size(0)
        max_token_len = self.max_token_len if max_token_len is None else max_token_len
        if not 1 <= max_token_len <= self.pos_decoder.pe.shape[1]:
            raise ValueError(
                f"max_token_len must be between 1 and {self.pos_decoder.pe.shape[1]}."
            )

        memory = self.encoder(self.pos_encoder(desc))
        memory_key_padding_mask = None
        full_tgt_mask = build_causal_mask(max_token_len, device)

        seqs = torch.full((bsz, 1, 1), self.sos_token, dtype=torch.long, device=device)
        scores_raw = torch.zeros((bsz, 1), device=device)
        lengths = torch.zeros((bsz, 1), dtype=torch.long, device=device)

        seqs, scores_raw, lengths = self._beam_search_step(
            seqs,
            scores_raw,
            lengths,
            memory,
            full_tgt_mask,
            beam_width,
            temperature,
            use_gnmt_length_penalty,
            length_penalty_alpha,
            memory_key_padding_mask,
        )

        for _ in range(max_token_len - 1):
            if (seqs[:, :, -1] == self.eos_token).all():
                break
            seqs, scores_raw, lengths = self._beam_search_step(
                seqs,
                scores_raw,
                lengths,
                memory,
                full_tgt_mask,
                beam_width,
                temperature,
                use_gnmt_length_penalty,
                length_penalty_alpha,
                memory_key_padding_mask,
            )

        final_seqs = pad_or_truncate_sequences(
            seqs[:, :, 1:], max_token_len, self.pad_token
        )
        if use_gnmt_length_penalty:
            final_scores = scores_raw / gnmt_length_penalty(
                lengths, length_penalty_alpha
            )
        else:
            final_scores = scores_raw

        return final_seqs, scores_raw, final_scores, lengths
