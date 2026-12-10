# Chapter 4 · Desc2MOF: translating numbers into a MOF recipe

> 中文版: [../zh/04-transformer-desc2mof.md](../zh/04-transformer-desc2mof.md) · Index: [../README.md](../README.md)

**Goals**

1. See Desc2MOF as machine translation: source "sentence" = 183 descriptor values, target sentence = MOF tokens.
2. Understand teacher forcing, the causal mask, and why the model needs SELFIES for new linkers.
3. Run beam search by hand, with and without the GNMT length penalty, and know exactly which variant EGMOF uses.

---

## 4.1 The architecture as translation

| Translation | Desc2MOF | Code |
| --- | --- | --- |
| source tokens | 183 scalars, each embedded by `Linear(1, 256)` + sinusoidal position | `EmbeddingWithPositionalEncoding` |
| encoder | 3 Transformer encoder layers, 8 heads | `Encoder` → memory `[B, 183, 256]` |
| target tokens | `[SOS] topo [CN] bb [SEP] … [EOS]`, vocabulary 1,885 | `TokenEmbedding`, `PositionalEncodingOnly` |
| decoder | 3 Transformer decoder layers with causal self-attention and cross-attention to the memory | `TransformerDecoder` |
| output | `Linear(256, 1885)` → logits | `output_head` |

Treating each descriptor as a "word" lets cross-attention learn which descriptors matter for which token: e.g. pore-size descriptors for the topology, metal-centred RACs for the node.

**Training (teacher forcing).** The decoder input is the true sequence shifted right (`[SOS] + seq`), the label is `seq + [EOS]` (`CSVDataset.make_target_data`). A causal mask (`torch.triu(..., diagonal=1)`) stops position `t` from peeking at `t+1…`. Cross-entropy averages over non-PAD targets. The preset sets `alpha: 0.1` and adds a structural combination loss. The reference topology, token role and expected connectivity determine the allowed vocabulary. The code sums incompatible probability mass over positions, averages over samples, and scales it by `alpha`. [Training loop](../../../src/egmof/desc2mof/model.py#L338-L382) · [Worked example](../model-derivations_en.md)

> 📖 **Textbook link.** Prince, *Understanding Deep Learning*, **Ch. 12 "Transformers"** (self- and cross-attention, encoder–decoder, masking). Bishop & Bishop, *Deep Learning*, **Ch. 12 "Transformers"**. Zhang, Lipton, Li & Smola, *Dive into Deep Learning* (CUP, 2023; numbering as in the print edition, online at en-v2.d2l.ai), **Ch. 10** (encoder–decoder, seq2seq, §10.8 beam search) and **Ch. 11 "Attention Mechanisms and Transformers"**. Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft), the chapter on machine translation and encoder–decoder models (chapter numbers change between drafts). Original: Vaswani *et al.*, NeurIPS 2017.

## 4.2 Why SELFIES

A library building block is one token (`N101`). A *new* organic linker must be spelled out atom by atom, and a string language for molecules is needed. SMILES (Weininger 1988) is compact but fragile: a random SMILES string is usually invalid (unbalanced brackets, unclosed rings). **SELFIES** (Krenn *et al.*, *Mach. Learn.: Sci. Technol.* **1**, 045024 (2020)) is designed so that *every* string decodes to some valid molecule: ring closures and branches refer to the next symbols by count, and valence is enforced during decoding.

EGMOF's SELFIES alphabet has 30 symbols (`selfies.txt`), including `[Lr]` for connection points. Two checks remain necessary even with SELFIES:

* the number of `[Lr]` must equal the slot's CN (a molecule can be valid but have the wrong number of arms);
* the string must be *canonical*: `encoder(decoder(s)) == s`. Decoding is robust, so a sloppy string may decode to a different molecule than intended; the round trip catches that.

## 4.3 Beam search, by hand

At inference the decoder generates left to right. Greedy decoding keeps the single best token each step; **beam search** keeps the `k` best partial sequences ranked by total log-probability. The default width is five. With weights available, the validator ranks valid beams by WMSE. Without weights, Python retains beam 0 if any beam in the group is valid, even when beam 0 fails the grammar check. [Selection](../../../src/egmof/generate.py#L149-L185)

**Toy example**, vocabulary {A, B, EOS}, `k = 2`. Log-probabilities given by the model (each row is a distribution: its probabilities sum to 1 up to rounding):

| step | prefix | log p(A) | log p(B) | log p(EOS) |
| --- | --- | --- | --- | --- |
| 1 | `SOS` | −0.4 | −1.2 | −3.5 |
| 2 | `SOS A` | −2.3 | −0.9 | −0.7 |
| 2 | `SOS B` | −2.3 | −2.6 | −0.2 |
| 3 | `SOS A B` | −2.2 | −1.9 | −0.3 |

* Step 1 keeps `A` (−0.4) and `B` (−1.2).
* Step 2 candidates: `A·EOS` −1.1, `A·B` −1.3, `B·EOS` −1.4, `A·A` −2.7, … Keep `A·EOS` (finished) and `A·B`.
* Step 3: `A·EOS` is **frozen**: it keeps score −1.1 and is not extended (EOS locking). `A·B` extends to `A·B·EOS` −1.6. Keep both; all beams have ended, stop.

Final ranking with raw scores: `A·EOS` (−1.1) > `A·B·EOS` (−1.6).

**Length penalty.** Raw log-probabilities favour short sequences (every token costs probability). GNMT (Wu *et al.*, 2016) divides by `lp(L) = ((5 + L)/6)^α`, where `L` counts generated tokens including EOS. With α = 0.6: `A·EOS` → −1.1 / 1.097 = −1.003; `A·B·EOS` → −1.6 / 1.188 = −1.346. Same order here, but in long MOF sequences (a typical two-connected library linker is ~36 SELFIES tokens) the penalty can change which beams survive.

**What EGMOF actually uses.** `Decoder.generate_beam` *supports* the GNMT penalty (`use_gnmt_length_penalty=True`), but `run_desc2mof` calls it with the default **`False`**, `temperature = 1`, and `max_token_len = 512`. The first version of `egmof-rs` hard-coded α = 0.6 and defaulted to a maximum of 64 tokens (`--max-len 64`); this guide's companion PR restored Python's defaults (`--length-penalty 0`, `--max-len 512`) and proves equality with a token-for-token test (Chapter 7).

**Temperature.** The search ranks by `log_softmax(logits / T)`. `T > 1` flattens the next-token distribution, `T < 1` sharpens it. With beam search (unlike sampling) `T` only changes how scores add up across steps, so its effect is milder than you might expect.

> 📖 **Textbook link.** Beam search and length normalisation: *Dive into Deep Learning* (CUP 2023), **§10.8 "Beam Search"** (§9.8 in the Chinese edition); Jurafsky & Martin, the machine-translation chapter (beam search, length normalisation). GNMT: Wu *et al.*, arXiv:1609.08144 (2016), §7.

## 4.4 Two implementation details worth knowing

1. **Why per-beam top-k is enough.** Python takes one `topk` over all `beam × vocab` candidates. Rust takes the top-k tokens of each beam, then the global top-k. Same result: candidates from one beam share the same length (hence the same penalty), so a candidate outside its own beam's top-k cannot be in the global top-k.
2. **Frozen beams.** Python keeps extending a finished beam with EOS (log-prob 0, length unchanged); Rust appends PAD. Both are stripped before validation and MOF2Desc, so the outputs are identical.

## Exercises

1. Redo the toy example with `k = 1` (greedy). Which sequence do you get?
2. With α = 2, what are the penalised scores of `A·EOS` and `A·B·EOS`? Does the order change?
3. Why is `max_len = 64` too small for EGMOF? (Hint: Chapter 1, median edge-linker length; the topology token, two median edge linkers (each with its CN and SEP) and EOS already need `1 + 2·(1 + 36 + 1) + 1 = 78` tokens, before any node.)
4. *(Code)* In `egmof-rs/src/beam.rs`, find where frozen beams are handled and where `lens[b] + 1` implements "EOS counts, SOS does not".

<details><summary>Answers</summary>

1. `A` then `EOS` (−0.7 beats −0.9): `A·EOS`.
2. `lp(2) = (7/6)² = 1.361` → −0.808; `lp(3) = (8/6)² = 1.778` → −0.900. Order unchanged, gap narrower.
3. 78 tokens before any node segment; the old cap truncated such sequences, producing invalid beams.
</details>
