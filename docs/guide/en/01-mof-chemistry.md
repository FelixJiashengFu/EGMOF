# Chapter 1 · MOFs as LEGO with a grammar

> 中文版: [../zh/01-mof-chemistry.md](../zh/01-mof-chemistry.md) · Index: [../README.md](../README.md)

**What you will be able to do after this chapter**

1. Read an EGMOF output name such as `pcu+N123+E10` and say what crystal it describes.
2. Explain why EGMOF can treat a 3-D crystal as a *short sentence* instead of thousands of atoms.
3. Check by hand whether a generated recipe is chemically consistent (the coordination-number rule that `is_valid` enforces).

---

## 1.1 What a metal–organic framework is

A metal–organic framework (MOF) is a crystalline solid built from two kinds of pieces:

| Piece | Chemistry | Typical example |
| --- | --- | --- |
| **Inorganic node** (secondary building unit, SBU) | a metal ion or a metal–oxo cluster with a fixed set of outward-pointing bonds | the Zn₄O(CO₂)₆ octahedron of MOF-5 (6 connection points) |
| **Organic linker** | a rigid organic molecule with two or more coordinating groups | terephthalate (1,4-benzenedicarboxylate, 2 connection points) |

Nodes and linkers are joined by strong coordination bonds and repeat periodically in three dimensions. The result is a porous scaffold with internal surface areas that can exceed several thousand m² g⁻¹, which is why MOFs are studied for gas storage (H₂, CH₄), separation (CO₂/N₂, Xe/Kr) and catalysis.

> 📖 **Textbook link.** The idea of building crystals from *directional* building units is the core of **reticular chemistry**: Yaghi, Kalmutzki & Diercks, *Introduction to Reticular Chemistry* (Wiley-VCH, 2019), the chapters on secondary building units and on topology. For coordination numbers and geometries of metal centres, any inorganic text works, e.g. Housecroft & Sharpe, *Inorganic Chemistry*, the chapters on d-block coordination complexes.

## 1.2 Topology: the blueprint

Strip a MOF down to "which piece is connected to which" and you get a **net**: vertices (nodes) joined by edges (linkers). Chemists name nets with three-letter **RCSR symbols**:

| Symbol | Vertex connectivity | Famous MOF |
| --- | --- | --- |
| `pcu` | 6-connected, primitive cubic | MOF-5 / IRMOF series |
| `dia` | 4-connected, diamond | many Zn/Cu tetrahedral MOFs |
| `srs` | 3-connected, chiral | SrSi₂ net |
| `acs` | 6-connected, trigonal prismatic | MIL-88 family |

A topology fixes, for each *slot* in the blueprint, how many connections the piece placed there must have. That number is the **coordination number (CN)** of the slot.

EGMOF's vocabulary contains **1,286 topologies** (`src/egmof/desc2mof/data/topology.txt`). For each one, `mof_topo_cn_dict.pkl` stores the CN of its node slots and the number of edge slots. You can inspect it yourself:

```python
import pickle
t = pickle.load(open("src/egmof/desc2mof/data/mof_topo_cn_dict.pkl", "rb"))
print(t["pcu"])   # (array([6]), 1)  -> one 6-c node slot, one edge slot
print(t["srs"])   # (array([3]), 1)  -> one 3-c node slot, one edge slot
```

Edges always join two nodes, so every edge slot has CN = 2. The list of CNs that a topology demands is therefore

```
expected_cns = node_cns + [2] * edge_count        # e.g. pcu -> [6, 2]
```

This one line (from `is_valid` in `src/egmof/desc2mof/utils.py`, and `topo_cn_dict` in the Rust `metadata.json`) is the whole chemical "grammar" that EGMOF checks.

> 📖 **Textbook link.** O'Keeffe, Peskov, Ramsden & Yaghi, "The Reticular Chemistry Structure Resource (RCSR) database of, and symbols for, crystal nets", *Acc. Chem. Res.* **41**, 1782 (2008); O'Keeffe & Yaghi, "Deconstructing the crystal structures of metal–organic frameworks and related materials into their underlying nets", *Chem. Rev.* **112**, 675 (2012). Batten, Neville & Turner, *Coordination Polymers: Design, Analysis and Application* (RSC, 2009) has a gentle chapter-length introduction to network topology.

## 1.3 PORMAKE: from a recipe to a crystal

[PORMAKE](https://github.com/Sangwon91/PORMAKE) (Lee *et al.*, *ACS Appl. Mater. Interfaces* 2021) assembles a 3-D crystal from three ingredients:

1. a topology (`pcu`),
2. a building block for every node slot (`N123`, a 6-connected metal cluster from its library),
3. a building block for every edge slot (`E10`, a 2-connected organic linker).

The MOF is then simply named `topology+node(s)+edge(s)`, e.g. **`pcu+N123+E10`**. EGMOF's data set is ~500k hypothetical MOFs generated this way, so a MOF *is* such a name, and generating a MOF means generating a name. `src/egmof/builder/build_MOFs.py` turns the name back into a `.cif` file.

## 1.4 The name as a token sentence

Desc2MOF does not write the name directly; it writes **tokens** (`bb2tkn` in `src/egmof/desc2mof/dataset.py`):

```text
[SOS]  pcu  [CN_6] N123 [SEP]  [CN_2] [H] [C] [=C] … [#CH0] [Lr] [SEP]  [EOS]
        │    └── node slot ──┘   └─── edge slot: E10 as 48 SELFIES tokens ───┘
     topology
```

Each building block is preceded by its CN token and closed by `[SEP]`. The 534 metal nodes (including `N123`) and the 20 edge identifiers in `metal_edge.txt` each use a single token. One special entry, `E0`, specifies a direct connection. The builder assigns `None` to that edge. Every organic building block is spelled out as a SELFIES string (Chapter 4): the 156 library edges and 92 organic library nodes stored in `bb2selfies.pkl` (`E10` included), and any new linker the model invents. The atoms that attach to the framework are marked with the dummy atom `[Lr]` (lawrencium, chosen because it never appears in real linkers), so the "CN" of a SELFIES block is the number of `[Lr]` it contains. These strings are long: over all 248 entries of `bb2selfies.pkl` the median is **44 SELFIES tokens** and the longest (the organic node `N704`) has **298**; the 156 two-connected edge linkers (`E*`) alone have a median of **36** and a maximum of 92, while the 92 multitopic organic nodes (`N*`, 3–8 `[Lr]` each) are longer. Keep those numbers in mind; they explain a real bug we fixed in the Rust engine (Chapter 7).

## 1.5 The validity rule, worked by hand

`is_valid` accepts a token sentence when all of the following hold:

1. it is not empty, and its first token is a known topology;
2. after splitting at `[SEP]` and dropping CN tokens, the number of segments equals `len(expected_cns)`;
3. each **single-token** segment is a library building block whose CN equals the slot's CN;
4. each **multi-token** (SELFIES) segment contains exactly `CN` copies of `[Lr]` and survives a SELFIES round trip, `encoder(decoder(s)) == s`.

**Worked example.** Topology `pcu` demands `[6, 2]`.

| Candidate | Verdict | Why |
| --- | --- | --- |
| `pcu [CN_6] N123 [SEP] [CN_2] E0 [SEP]` | ✅ valid | `N123` fits the six-connected node slot, `E0` fits the two-ended edge slot |
| `pcu [CN_6] N123 [SEP]` | ❌ | 1 segment, expected 2 |
| `pcu [CN_6] E0 [SEP] [CN_2] N123 [SEP]` | ❌ | slot 0 needs CN 6, while `E0` represents a two-ended edge slot (nodes precede edges) |
| `pcu [CN_6] N123 [SEP] [CN_2] [C][=C][Lr] [SEP]` | ❌ | SELFIES edge has one `[Lr]`, the slot needs 2 |

You can reproduce the verdicts with the Rust CLI, which prints the same failure reasons as Python's `log_list`:

```bash
egmof-rs validate --models-dir models --input my_tokens.json
```

(`my_tokens.json` holds a list of token-id lists. Start each one with `[SOS]` = 1, as Rust beams do; for output of Python's `generate_beam`, which has its `[SOS]` removed, prepend the 1 yourself.)

The example CIF labels each direct edge as `None`. In the same crystal you can compare the connectivity of a node to the chemical coordination of an individual copper atom. [Worked cell example](../structure-and-adsorption_en.md) · [Assembly code](../../../src/egmof/builder/build_MOFs.py)

## 1.6 Why this representation is clever (and what it cannot do)

* **Validity for free.** A 3-D generator must learn bond lengths, angles and periodicity. A name generator only has to satisfy the CN rule above; PORMAKE does the geometry.
* **Small vocabulary.** 1,885 tokens describe ~10⁵–10⁶ MOFs.
* **Limits.** Only MOFs expressible as *one topology + PORMAKE-style blocks* exist in this world; interpenetration, defects, disorder and flexible frameworks are invisible. A recipe that passes `is_valid` can still fail geometrically when assembled (the atom-count limit, the metal-free (`COF`) check and the 4.5 Å minimum cell length in `builder/build_MOFs.py` and `egmof.py` catch some of these).

## Exercises

1. Using `mof_topo_cn_dict.pkl`, list three topologies whose `expected_cns` has length 4. How many building blocks does such a MOF need?
2. Why does EGMOF place node segments before edge segments? What would break in `is_valid` if a model emitted them in the opposite order?
3. Count the `[Lr]` tokens in the SELFIES of `E1` (`bb2selfies.pkl`). Is it a valid edge?
4. *(Chemistry)* MOF-5 is often described as `pcu`. Which piece is the 6-c node and which the edge?

<details><summary>Hints</summary>

1. `[k for k, v in t.items() if len(v[0]) + int(v[1]) == 4][:3]`; four (two nodes, two edges, or three nodes and one edge…).
2. `expected_cns` is built as node CNs followed by edge CNs and compared position by position.
3. Two `[Lr]`, so CN 2: valid as an edge.
4. The Zn₄O(CO₂)₆ cluster is the 6-c node; the terephthalate linker is the edge.
</details>
