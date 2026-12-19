import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def cal_wmse(
    pred_desc: torch.Tensor, target_desc: torch.Tensor, weights
) -> torch.Tensor:
    """Calculate weighted MSE between predicted and target descriptors."""
    if pred_desc.shape != target_desc.shape:
        raise ValueError("Predicted and target descriptors must have matching shapes.")
    mse = F.mse_loss(pred_desc, target_desc, reduction="none")
    w = torch.as_tensor(weights, dtype=mse.dtype, device=mse.device)
    if w.shape != (mse.shape[-1],):
        raise ValueError("Provide one WMSE weight per descriptor.")
    total_weight = w.sum()
    if not torch.isfinite(w).all() or (w < 0).any() or not torch.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("WMSE weights must be finite, non-negative and have a positive finite sum.")
    weighted_mse = mse * w
    wmse = weighted_mse.sum(dim=-1) / total_weight
    return wmse


def sk_predict(desc_pred: np.ndarray, sk_model, sk_scaler) -> np.ndarray:
    """Predict property from descriptor using sklearn model."""
    desc_scaled = sk_scaler.encode(desc_pred)
    pred_scaled = sk_model.predict(desc_scaled)
    return sk_scaler.decode_target(pred_scaled)


def _parse_mof_output(all_output: list, SEP_TOKEN_ID: int):
    """Parse MOF token output, returns (valid_mask, log_list)."""
    from .desc2mof.utils import is_valid as _is_valid

    return _is_valid(all_output, SEP_TOKEN_ID)


def run_desc2mof(
    model,
    target_desc: torch.Tensor,
    scaler,
    feature_names: list[str],
    feature_name_dir: str | Path,
    topk: int = 5,
    temperature: float = 1.0,
    batch_size: int = 256,
    num_workers: int = 0,
    device: str = "cuda",
    decode_names: bool = True,
):
    """Run desc2mof inference: descriptor → MOF tokens (beam search)."""
    from .desc2mof import MOFGenDataset, decode_token2mof

    if target_desc.ndim != 2 or target_desc.shape[0] == 0:
        raise ValueError("target_desc must contain at least one descriptor row [N, D].")
    if not 1 <= topk <= model.total_vocab_size:
        raise ValueError(f"topk must be between 1 and {model.total_vocab_size}.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")

    model = model.to(device).eval()

    desc_np = target_desc.detach().cpu().numpy()
    target_df = pd.DataFrame(desc_np, columns=feature_names)
    target_data = MOFGenDataset(
        target_df, scaled=True, scaler=scaler, feature_name_dir=feature_name_dir
    )
    target_loader = DataLoader(
        target_data, batch_size=batch_size, num_workers=num_workers, shuffle=False
    )

    preds_output = []
    for batch in tqdm(target_loader, desc="desc2mof inference"):
        with torch.no_grad():
            desc_batch, _ = batch
            desc_batch = desc_batch.to(device)
            preds, _, _, _ = model.generate_beam(
                desc_batch,
                temperature=temperature,
                beam_width=topk,
            )
            preds_output.append(preds.detach().cpu())
    preds_output = torch.concat(preds_output)
    all_output = preds_output.flatten(0, 1).tolist()
    mof_names = decode_token2mof(all_output) if decode_names else None
    return all_output, mof_names, target_data


def run_mof2desc_and_select(
    model,
    all_output: list,
    target_data,
    feature_size: int,
    weights=None,
    sk_model=None,
    sk_scaler=None,
    desc2mof_scaler=None,
    topk: int = 5,
    wmse_target: float = 0.5,
    batch_size: int = 256,
    num_workers: int = 0,
    device: str = "cuda",
    return_descriptor: bool = False,
    feature_names: list[str] | None = None,
):
    """Run mof2desc, compute wmse, and select best MOFs."""
    from .desc2mof import SEP_TOKEN, decode_token2mof
    from .mof2desc import Desc2MOFOutputDataset

    model = model.to(device)
    model.eval()

    descriptors = torch.as_tensor(target_data.x).reshape(-1, feature_size)
    num_samples = len(descriptors)
    if topk <= 0 or num_samples == 0 or len(all_output) != num_samples * topk:
        raise ValueError("Expected topk candidate beams for each target descriptor.")

    valid_mask, log_list = _parse_mof_output(all_output, SEP_TOKEN_ID=SEP_TOKEN)
    valid_mask_reshaped = valid_mask.reshape(num_samples, topk)

    candidate_sample_ids: list[int] = []
    candidate_beam_ids: list[int] = []
    if weights is not None:
        for sample_idx in range(num_samples):
            valid_beams = np.flatnonzero(valid_mask_reshaped[sample_idx])
            if len(valid_beams) > 0:
                for beam_idx in valid_beams:
                    candidate_sample_ids.append(sample_idx)
                    candidate_beam_ids.append(int(beam_idx))
            else:
                candidate_sample_ids.append(sample_idx)
                candidate_beam_ids.append(0)
    else:
        selected_beams = valid_mask_reshaped.argmax(axis=1)
        candidate_sample_ids = list(range(num_samples))
        candidate_beam_ids = [int(b) for b in selected_beams]

    candidate_outputs = [
        all_output[sample_idx * topk + beam_idx]
        for sample_idx, beam_idx in zip(candidate_sample_ids, candidate_beam_ids)
    ]
    x_tensor = descriptors[candidate_sample_ids]
    max_len = getattr(getattr(model, "model", None), "max_len", 512)
    mof2desc_dataset = Desc2MOFOutputDataset(
        candidate_outputs, x_tensor, scaled=False, max_len=max_len
    )
    mof2desc_loader = DataLoader(
        mof2desc_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    wmse_output, mof2desc_preds = [], []
    for batch in tqdm(mof2desc_loader, desc="mof2desc inference"):
        with torch.no_grad():
            target_desc, token_ids, attention_mask = batch
            batch_max_len = max(1, int(attention_mask.sum(dim=1).max().item()))
            token_ids = token_ids[:, :batch_max_len].to(device)
            attention_mask = attention_mask[:, :batch_max_len].to(device)
            target_desc = target_desc.to(device)
            pred_desc = model(token_ids, attention_mask)
            if weights is not None:
                wmse = cal_wmse(pred_desc, target_desc, weights)
                wmse_output.append(wmse.cpu())
            mof2desc_preds.append(pred_desc.cpu())

    cand_preds = torch.concat(mof2desc_preds).numpy()
    if desc2mof_scaler is not None:
        cand_preds_decoded = desc2mof_scaler.decode(cand_preds)
    else:
        cand_preds_decoded = cand_preds

    sample_idx_arr = np.asarray(candidate_sample_ids, dtype=np.intp)
    beam_idx_arr = np.asarray(candidate_beam_ids, dtype=np.intp)

    mof2desc_preds_decoded = np.full(
        (num_samples, topk, feature_size),
        np.nan,
        dtype=np.result_type(cand_preds_decoded.dtype, np.float32),
    )
    mof2desc_preds_decoded[sample_idx_arr, beam_idx_arr] = cand_preds_decoded

    if weights is not None:
        wmse_cand = torch.concat(wmse_output).numpy()
        wmse_reshaped = np.full(
            (num_samples, topk),
            np.inf,
            dtype=np.result_type(wmse_cand.dtype, np.float32),
        )
        wmse_reshaped[sample_idx_arr, beam_idx_arr] = wmse_cand
    else:
        wmse_reshaped = None

    row_idx = np.arange(num_samples)
    if wmse_reshaped is not None:
        scorable = valid_mask_reshaped & np.isfinite(wmse_reshaped)
        wmse_masked = np.where(scorable, wmse_reshaped, np.inf)
        min_indices = wmse_masked.argmin(axis=1)
        best_wmse = wmse_reshaped[row_idx, min_indices]
        final_mask = scorable.any(axis=1) & (best_wmse < wmse_target)
    else:
        min_indices = valid_mask_reshaped.argmax(axis=1)
        best_wmse = None
        final_mask = valid_mask_reshaped.any(axis=1)

    best_mof_names = decode_token2mof(
        [all_output[int(s * topk + b)] for s, b in zip(row_idx, min_indices)]
    )

    result_df = pd.DataFrame({"filename": best_mof_names})
    if best_wmse is not None:
        result_df["wmse"] = best_wmse

    best_descriptors = mof2desc_preds_decoded[row_idx, min_indices]
    if sk_model is not None and sk_scaler is not None:
        finite_rows = np.isfinite(best_descriptors).all(axis=1)
        prop_preds = np.full(len(best_descriptors), np.nan)
        if finite_rows.any():
            prop_preds[finite_rows] = sk_predict(best_descriptors[finite_rows], sk_model, sk_scaler).reshape(-1)
        result_df["pred_value"] = prop_preds

    if return_descriptor:
        desc_cols = feature_names if feature_names is not None else list(range(feature_size))
        desc_df = pd.DataFrame(best_descriptors, columns=desc_cols, index=result_df.index)
        result_df = pd.concat([result_df, desc_df], axis=1)

    return result_df[final_mask], result_df[~final_mask], log_list
