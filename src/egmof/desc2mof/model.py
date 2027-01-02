from __future__ import annotations

import lightning as pl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from . import __desc2mof_dir__
from .dataset import (
    EOS_TOKEN,
    MOF_ENCODE_DICT,
    PAD_TOKEN,
    SEP_TOKEN,
    SOS_TOKEN,
)
from .decoding import Decoder
from .evaluation import (
    VocabRanges,
    _build_combination_mask_metadata,
    aggregate_test_epoch_metrics,
    build_class_masks,
    cal_combination_loss,
    compute_block_all_correct_total,
    compute_edge_all_correct_total,
    compute_prediction_metrics,
    topk_token_metrics,
)
from .layers import (
    EmbeddingWithPositionalEncoding,
    Encoder,
    PositionalEncodingOnly,
    TokenEmbedding,
    TransformerDecoder,
)
from .utils import decode_token2mof, is_valid

__all__ = [
    "Decoder",
    "Desc2MOF",
    "EmbeddingWithPositionalEncoding",
    "Encoder",
    "PositionalEncodingOnly",
    "TokenEmbedding",
    "TransformerDecoder",
    "cal_combination_loss",
    "topk_token_metrics",
]


class Desc2MOF(pl.LightningModule):
    """LightningModule for generating MOF structure tokens from a descriptor.

    Uses a Transformer Encoder-Decoder trained with Seq2Seq cross-entropy loss
    and an optional structural combination penalty (``cal_combination_loss``).
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        self.hid_dim = config["hid_dim"]
        self.num_heads = config.get("num_heads", 8)
        self.lr = config["learning_rate"]
        self.warmup_step = config["warmup_steps"]
        self.alpha = config.get("alpha", 0)
        self.max_len = config.get("max_len", 512)
        self.desc_dim = config["feature_size"]
        self.topo_size = config["topo_size"]
        self.cn_size = config["cn_size"]
        self.metal_node_size = config["metal_node_size"]
        self.metal_edge_size = config["metal_edge_size"]
        self.selfies_size = config["selfies_size"]
        self.temperature = config.get("temperature", 1)
        self.max_token_len = config.get("max_token_len", 512)

        self.total_vocab_size = len(MOF_ENCODE_DICT)
        self.sos_token = SOS_TOKEN
        self.eos_token = EOS_TOKEN
        self.pad_token = PAD_TOKEN
        self.sep_token = SEP_TOKEN

        self.encoder = Encoder(self.config)
        self.model = Decoder(
            self.config,
            self.encoder,
            self.hid_dim,
            self.total_vocab_size,
            self.pad_token,
            self.sos_token,
            self.eos_token,
            self.sep_token,
            decoder_layers=config["num_layers"],
            num_heads=config["num_heads"],
            max_len=self.max_len,
        )

        self.validation_outputs: list[dict] = []
        self.test_outputs: list[dict] = []
        self.pred_outputs: list[dict] = []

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

        self.vocab_ranges = VocabRanges(
            topo_start=self.topo_start,
            topo_end=self.topo_end,
            node_start=self.node_start,
            node_end=self.node_end,
            edge_start=self.edge_start,
            edge_end=self.edge_end,
            selfies_start=self.selfies_start,
            selfies_end=self.selfies_end,
            cn_start=self.cn_start,
            cn_end=self.cn_end,
        )

        self.edge_cn_ids = torch.tensor([MOF_ENCODE_DICT["[CN_2]"]], dtype=torch.long)
        self.node_cn_ids = torch.tensor(
            [MOF_ENCODE_DICT[f"[CN_{k}]"] for k in [3, 4, 5, 6, 7, 8, 9, 10, 12, 24]],
            dtype=torch.long,
        )

        assert self.cn_end == self.total_vocab_size
        self._init_combination_masks()

    def _init_combination_masks(self) -> None:
        """Precompute valid-token masks per segment role/CN for combination loss."""
        mask_table, cn_id_to_val, cn_row_idx, bb_row_idx = (
            _build_combination_mask_metadata(
                total_vocab_size=self.total_vocab_size,
                topo_start=self.topo_start,
                topo_end=self.topo_end,
                selfies_start=self.selfies_start,
                selfies_end=self.selfies_end,
                pad_token=self.pad_token,
                sep_token=self.sep_token,
                eos_token=self.eos_token,
            )
        )
        self._cn_id_to_val = cn_id_to_val
        self._cn_row_idx = cn_row_idx
        self._bb_row_idx = bb_row_idx
        self.register_buffer("_comb_mask_table", mask_table, persistent=False)

    def cal_combination_loss(
        self, logits: torch.Tensor, target_output: torch.Tensor
    ) -> torch.Tensor:
        """Compute structural combination penalty over invalid token probabilities."""
        return cal_combination_loss(
            logits,
            target_output,
            mask_table=self._comb_mask_table,
            cn_id_to_val=self._cn_id_to_val,
            cn_row_idx=self._cn_row_idx,
            bb_row_idx=self._bb_row_idx,
            pad_token=self.pad_token,
            sep_token=self.sep_token,
            eos_token=self.eos_token,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Forward pass calling the underlying Decoder model."""
        return self.model(x, y)

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Perform a single teacher-forced training step."""
        desc, target_input, target_output = batch
        logits = self(desc, target_input)

        ce_loss = F.cross_entropy(
            logits.view(-1, self.total_vocab_size),
            target_output.view(-1),
            ignore_index=self.pad_token,
        )

        if self.alpha > 0:
            comb_loss = self.cal_combination_loss(logits, target_output)
            loss = ce_loss + self.alpha * comb_loss
            self.log(
                "train_ce_loss", ce_loss, sync_dist=True, on_epoch=True, on_step=False
            )
            self.log(
                "train_comb_loss",
                comb_loss,
                sync_dist=True,
                on_epoch=True,
                on_step=False,
            )
        else:
            loss = ce_loss

        self.log("train_loss", loss, sync_dist=True, on_epoch=True, on_step=False)
        return loss

    def on_validation_start(self) -> None:
        self.validation_outputs = []

    def validation_step(self, batch: list[torch.Tensor], batch_idx: int) -> dict:
        desc, target_input, target_output = batch
        logits = self(desc, target_input)

        loss = F.cross_entropy(
            logits.view(-1, self.total_vocab_size),
            target_output.view(-1),
            ignore_index=self.pad_token,
        )

        batch_size = desc.size(0)
        output = {
            "val_loss": loss.item() * batch_size,
            "batch_size": batch_size,
        }
        self.validation_outputs.append(output)
        return output

    def on_validation_epoch_end(self) -> None:
        totals = {
            k: sum(x[k] for x in self.validation_outputs)
            for k in ["val_loss", "batch_size"]
        }
        avg_loss = totals["val_loss"] / totals["batch_size"]
        self.log("val/avg_val_loss", avg_loss, prog_bar=True, sync_dist=True)

    def on_test_start(self) -> None:
        self.test_outputs = []

    def test_step(self, batch: list[torch.Tensor], batch_idx: int) -> dict:
        """Evaluate teacher-forced top-1, top-5, and autoregressive generation accuracy."""
        desc, target_input, target_output = batch
        mask = target_output != self.pad_token
        logits = self(desc, target_input)

        loss = F.cross_entropy(
            logits.view(-1, self.total_vocab_size),
            target_output.view(-1),
            ignore_index=self.pad_token,
        )

        class_masks = build_class_masks(target_output, mask, self.vocab_ranges)

        preds_top1 = logits.argmax(dim=-1)
        correct_top1 = (preds_top1 == target_output) & mask
        top1_metrics, node_all_total_top1, _ = compute_prediction_metrics(
            correct_top1,
            mask,
            class_masks,
            target_output,
            self.node_cn_ids,
            self.edge_cn_ids,
            self.sep_token,
            self.pad_token,
            suffix="_top1",
        )

        _, _, correct_top5, _ = topk_token_metrics(
            logits, target_output, self.pad_token, k=5
        )
        top5_metrics, node_all_total_top5, _ = compute_prediction_metrics(
            correct_top5,
            mask,
            class_masks,
            target_output,
            self.node_cn_ids,
            self.edge_cn_ids,
            self.sep_token,
            self.pad_token,
            suffix="_top5",
        )

        preds = self.generate(desc)
        correct_ar = (preds == target_output) & mask
        ar_metrics, node_all_total, edge_all_total = compute_prediction_metrics(
            correct_ar,
            mask,
            class_masks,
            target_output,
            self.node_cn_ids,
            self.edge_cn_ids,
            self.sep_token,
            self.pad_token,
            suffix="",
        )

        assert node_all_total == node_all_total_top1 == node_all_total_top5

        batch_size = desc.size(0)
        output = {
            "batch_size": batch_size,
            "test_loss": loss.item() * batch_size,
            **ar_metrics,
            **top1_metrics,
            **top5_metrics,
            "token_total": mask.sum().item(),
            "topo_total": class_masks["topo"].sum().item(),
            "node_total": class_masks["node"].sum().item(),
            "edge_total": class_masks["edge"].sum().item(),
            "selfies_total": class_masks["selfies"].sum().item(),
            "cn_total": class_masks["cn"].sum().item(),
            "node_all_total": node_all_total,
            "edge_all_total": edge_all_total,
            "pred_tokens": preds,
        }
        self.test_outputs.append(output)
        return output

    def on_test_epoch_end(self) -> None:
        """Aggregate test epoch metrics, optionally save predictions, and log results."""
        all_pred_tokens = torch.concat(
            [x["pred_tokens"] for x in self.test_outputs], dim=0
        )
        mof_name_pred = ["+".join(token) for token in decode_token2mof(all_pred_tokens)]
        if self.config.get("save_test", False):
            exp_name = self.config["exp_name"]
            pd.DataFrame(mof_name_pred, columns=["filename"]).to_csv(
                f"{exp_name}_mof_name_pred.csv", index=None
            )

        for metric_name, value, prog_bar in aggregate_test_epoch_metrics(
            self.test_outputs
        ):
            self.log(metric_name, value, prog_bar=prog_bar, sync_dist=True)

    def on_predict_epoch_start(self) -> None:
        self.pred_outputs = []

    def predict_step(self, batch: list[torch.Tensor], batch_idx: int) -> None:
        desc, desc_origin = batch
        pred = self.generate(desc, temperature=self.temperature)
        self.pred_outputs.append(
            {"desc": desc_origin.detach().cpu(), "pred": pred.detach().cpu()}
        )

    def on_predict_epoch_end(self) -> None:
        local_desc = torch.cat([out["desc"] for out in self.pred_outputs], dim=0).to(
            self.device
        )
        local_pred = torch.cat([out["pred"] for out in self.pred_outputs], dim=0).to(
            self.device
        )

        all_desc_tensors = self.all_gather(local_desc)
        all_pred_tensors = self.all_gather(local_pred)

        if self.trainer.is_global_zero:
            all_input = torch.cat(list(all_desc_tensors), dim=0).cpu()
            all_output = torch.cat(list(all_pred_tensors), dim=0).cpu()

            feature_name_dir = self.config.get(
                "feature_name_dir",
                f"{__desc2mof_dir__}/../desc2mof/data/feature_name.txt",
            )
            with open(feature_name_dir, "r") as g:
                feature_names = [line.strip() for line in g]

            exp_name = self.config.get("exp_name", "pred")
            mof_names = decode_token2mof(all_output)
            valid_mask, _ = is_valid(all_output, SEP_TOKEN_ID=SEP_TOKEN)

            final_mof = mof_names[valid_mask].reshape(-1, 1)
            final_descs = all_input[valid_mask].reshape(-1, self.desc_dim)

            final_outputs = np.concatenate([final_descs, final_mof], axis=1)
            final_df = pd.DataFrame(final_outputs, columns=feature_names + ["filename"])
            final_df.to_csv(f"{exp_name}_valid_pred_mof.csv", index=None)
            self.pred_outputs.clear()

    def _block_all_correct_total_from_preds(
        self,
        pred_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        cn_ids: torch.Tensor,
    ) -> tuple[float, float]:
        return compute_block_all_correct_total(
            pred_ids == tgt_ids, tgt_ids, cn_ids, self.sep_token, self.pad_token
        )

    def _block_all_correct_total_from_correct_matrix(
        self,
        correct_matrix: torch.Tensor,
        tgt_ids: torch.Tensor,
        cn_ids: torch.Tensor,
    ) -> tuple[float, float]:
        return compute_block_all_correct_total(
            correct_matrix, tgt_ids, cn_ids, self.sep_token, self.pad_token
        )

    def _edge_all_correct_total_from_preds(
        self, pred_ids: torch.Tensor, tgt_ids: torch.Tensor
    ) -> tuple[float, float]:
        return compute_edge_all_correct_total(
            pred_ids == tgt_ids, tgt_ids, self.sep_token, self.eos_token
        )

    def _edge_all_correct_total_from_correct_matrix(
        self, correct_matrix: torch.Tensor, tgt_ids: torch.Tensor
    ) -> tuple[float, float]:
        return compute_edge_all_correct_total(
            correct_matrix, tgt_ids, self.sep_token, self.eos_token
        )

    def generate(self, desc: torch.Tensor, temperature: float = 1) -> torch.Tensor:
        """Generate token sequences autoregressively via the underlying Decoder."""
        return self.model.generate(
            desc,
            pad_token=self.pad_token,
            eos_token=self.eos_token,
            max_token_len=self.max_token_len,
            temperature=temperature,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)

        if self.trainer.max_steps == -1:
            max_steps = self.trainer.estimated_stepping_batches
        else:
            max_steps = self.trainer.max_steps

        if isinstance(self.warmup_step, float):
            warmup_steps = int(max_steps * self.warmup_step)
        else:
            warmup_steps = self.warmup_step

        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps
        )
        sched = {"scheduler": scheduler, "interval": "step"}
        return [optimizer], [sched]
