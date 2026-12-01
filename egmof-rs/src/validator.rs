use rayon::prelude::*;

use crate::metadata::Metadata;

pub fn decode_token2mof(seq: &[i64], meta: &Metadata) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for &tok in seq {
        if tok == meta.special_tokens.sos || tok == meta.special_tokens.pad {
            continue;
        }
        if tok == meta.special_tokens.eos {
            break;
        }
        if tok >= meta.ranges.cn_start && tok < meta.ranges.cn_end {
            continue;
        }
        if tok == meta.special_tokens.sep {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if let Some(s) = meta.vocab_decode.get(tok as usize) {
            cur.push_str(s);
        }
        if tok >= meta.ranges.topo_start && tok < meta.ranges.topo_end {
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts.join("+")
}

pub fn is_valid(seq: &[i64], meta: &Metadata) -> bool {
    let mut trimmed = Vec::with_capacity(seq.len());
    for &tok in seq {
        if tok == meta.special_tokens.sos || tok == meta.special_tokens.pad {
            continue;
        }
        if tok == meta.special_tokens.eos {
            break;
        }
        trimmed.push(tok);
    }
    if trimmed.is_empty() {
        return false;
    }

    let topo_id = trimmed[0];
    let Some(expected_cns) = meta.topo_cn_dict.get(&topo_id.to_string()) else {
        return false;
    };

    // Split by SEP into building-block segments (excluding CN tokens)
    let mut segments: Vec<Vec<i64>> = Vec::new();
    let mut current: Vec<i64> = Vec::new();
    for &tok in &trimmed[1..] {
        if tok == meta.special_tokens.sep {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
        } else if tok < meta.ranges.cn_start || tok >= meta.ranges.cn_end {
            current.push(tok);
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }

    if segments.len() != expected_cns.len() {
        return false;
    }

    for (seg, &exp_cn) in segments.iter().zip(expected_cns.iter()) {
        if seg.len() == 1 {
            let bb_id = seg[0];
            match meta.bb_cn_dict.get(&bb_id.to_string()) {
                Some(&actual_cn) if actual_cn == exp_cn => {}
                _ => return false,
            }
        } else {
            let lr_count = seg.iter().filter(|&&t| t == meta.lr_token_id).count();
            if lr_count != exp_cn {
                return false;
            }
            let all_selfies = seg
                .iter()
                .all(|&t| t >= meta.ranges.selfies_start && t < meta.ranges.selfies_end);
            if !all_selfies {
                return false;
            }
        }
    }
    true
}

pub fn validate_batch(seqs: &[Vec<i64>], meta: &Metadata) -> (Vec<bool>, Vec<String>) {
    seqs.par_iter()
        .map(|s| (is_valid(s, meta), decode_token2mof(s, meta)))
        .unzip()
}
