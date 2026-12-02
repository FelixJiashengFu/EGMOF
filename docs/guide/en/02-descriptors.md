# Chapter 2 · 183 numbers that stand in for a crystal

> 中文版: [../zh/02-descriptors.md](../zh/02-descriptors.md) · Index: [../README.md](../README.md)

**Goals**

1. Compute a revised autocorrelation (RAC) by hand and say what it measures.
2. Explain the 7 Zeo++ pore descriptors physically.
3. Understand why *standardisation* (z-scores) and its tiny `eps = 1e-6` matter, including the 27 columns whose standard deviation is exactly zero.

EGMOF never lets a neural network see atoms. Every MOF is summarised by a fixed, ordered vector of **183 descriptors** (`src/egmof/desc2mof/data/feature_name.txt`): **176 RACs** that encode chemistry and **7 Zeo++ features** that encode pore geometry. The descriptor vector is the "interlingua" between the property model (Chapter 3) and the structure model (Chapter 4).

---

## 2.1 Autocorrelation on a molecular graph

Treat the crystal as a graph: atoms are vertices, bonds are edges, and `d_ij` is the number of bonds on the shortest path between atoms `i` and `j`. Give every atom a scalar property `p_i` (electronegativity, nuclear charge, …). The classic **Moreau–Broto autocorrelation** at depth `d` is

```
P_d = Σ_i Σ_j  p_i · p_j · δ(d_ij, d)
```

i.e. "add up the property products of all atom pairs that are exactly `d` bonds apart". Depth 0 is each atom with itself; depth 1 is bonded pairs; and so on.

**Revised** autocorrelations (Janet & Kulik, *J. Phys. Chem. A* **121**, 8939 (2017)) make two changes that suit transition-metal chemistry:

* the outer sum runs only over a **start scope** `S` (e.g. the metal centres), so the descriptor focuses on the chemically important part;
* a **difference** variant measures contrast rather than product:

```
P_d(S, p) = Σ_{i∈S} Σ_{j}  p_i · p_j      · δ(d_ij, d)
D_d(S, p) = Σ_{i∈S} Σ_{j} (p_i − p_j)    · δ(d_ij, d)
```

(For MOFs, molSimplify divides the `mc` sums by the number of metal atoms and averages the other scopes over linkers or SBUs. That is why `mc-I-0-all` is exactly 1 for every MOF, see §2.4.)

### Worked example

Take the fragment Zn–O–C with Pauling electronegativities χ(Zn) = 1.65, χ(O) = 3.44, χ(C) = 2.55, and start scope S = {Zn}:

| depth `d` | pairs `(i∈S, j)` | `P_d(S, χ)` | `D_d(S, χ)` |
| --- | --- | --- | --- |
| 0 | (Zn, Zn) | 1.65² = **2.72** | 1.65 − 1.65 = **0** |
| 1 | (Zn, O) | 1.65 × 3.44 = **5.68** | 1.65 − 3.44 = **−1.79** |
| 2 | (Zn, C) | 1.65 × 2.55 = **4.21** | 1.65 − 2.55 = **−0.90** |

Two lessons: (i) `D_0` is identically zero for every molecule, so it carries no information; (ii) the negative `D_1` says "the metal is bound to something much more electronegative", which is chemically the statement "Zn is coordinated by oxygen".

```python
# check it yourself (pure Python)
chi = {"Zn": 1.65, "O": 3.44, "C": 2.55}
path = ["Zn", "O", "C"]               # d(Zn, path[k]) = k
P = [chi["Zn"] * chi[a] for a in path]
D = [chi["Zn"] - chi[a] for a in path]
print([round(x, 2) for x in P], [round(x, 2) for x in D])
```

> 📖 **Textbook link.** Autocorrelation descriptors: Todeschini & Consonni, *Molecular Descriptors for Chemoinformatics* (Wiley-VCH, 2009), entry "autocorrelation descriptors"; Leach & Gillet, *An Introduction to Chemoinformatics* (Springer, rev. ed. 2007), Ch. 3 "Molecular Descriptors"; Gasteiger & Engel (eds.), *Chemoinformatics: A Textbook* (Wiley-VCH, 2003), the chapter on calculating structure descriptors. MOF-specific RACs: Moosavi *et al.*, *Nat. Commun.* **11**, 4068 (2020).

## 2.2 The 176 RACs in EGMOF

The column names follow `{scope}-{property}-{depth}-all`, e.g. `mc-chi-1-all`, `D_lc-Z-2-all`, except the 20 linker columns `f-lig-{property}-{depth}` (e.g. `f-lig-chi-0`), which have no `-all` suffix:

| Scope prefix | Meaning | Product / difference | Properties | Depths | Count |
| --- | --- | --- | --- | --- | --- |
| `f-*-all` | whole metal SBU (full-scope RACs on each SBU graph, averaged over SBUs; molSimplify's `f-sbu-*`) | P | χ, Z, I, T, S | 0–3 | 20 |
| `mc`, `D_mc` | metal centres | P + D | χ, Z, I, T, S | 0–3 | 40 |
| `f-lig-*` | whole linker (averaged over linkers; molSimplify's `f-link-*`) | P | χ, Z, I, T, S | 0–3 | 20 |
| `lc`, `D_lc` | linker atoms that bind the metal | P + D | χ, Z, I, T, S, α | 0–3 | 48 |
| `func`, `D_func` | functional groups | P + D | χ, Z, I, T, S, α | 0–3 | 48 |

Properties: χ electronegativity, Z nuclear charge, I identity (`p = 1`, so `P_d` just counts pairs), T topology (coordination number of the atom), S covalent radius, α polarisability. 20 + 40 + 20 + 48 + 48 = 176. They are computed by `molSimplify` inside `src/egmof/descriptors/get_all_descriptors.py`.

## 2.3 The 7 pore descriptors (Zeo++)

Zeo++ (Willems *et al.*, *Microporous Mesoporous Mater.* **149**, 134 (2012)) computes `sa` and `vf` by Monte-Carlo sampling with a spherical probe of radius 1.2 Å (`-sa` / `-vol 1.2 1.2 N`), reads `cv` and `density` from the cell, and gets `di`, `df` and `dif` from the Voronoi network of the pore space (`-res`, no probe):

| Column | Meaning | Why a chemist cares |
| --- | --- | --- |
| `sa` | accessible surface area per volume (m² cm⁻³, Zeo++ `ASA_m^2/cm^3`) | more surface → more adsorption sites |
| `cv` | unit-cell volume (Å³) | normalises everything else |
| `density` | crystal density (g cm⁻³) | converts gravimetric ↔ volumetric uptake |
| `vf` | void fraction | how much of the crystal is empty |
| `di` | largest included sphere (Å) | size of the biggest cavity |
| `df` | largest free sphere (Å) | biggest molecule that can *diffuse through* |
| `dif` | largest included sphere along the free path (Å) | cavity size along that path |

**Units are part of the descriptor.** Zeo++ prints the surface area three ways on one line (`ASA_A^2` per cell, `ASA_m^2/cm^3`, `ASA_m^2/g`). The training data use m² cm⁻³: `sa` in `mean_all.csv` is 1769 ± 783, an intensive quantity, whereas a per-cell area would spread like `cv` (20568 ± 20991 Å³). Until this guide's companion PR, `get_all_descriptors.py` stored the per-cell value, which is off by the factor `cv / 10⁴ Å³` and so differs from cell to cell. Descriptors computed from new CIFs (for example when training Prop2Desc on your own data) would have reached the models in the wrong unit.

For volumetric H₂ uptake (g/L) at 77 K and 5 bar, Fig. 5c of the paper shows that `vf` and `sa` are the descriptors the diffusion model shifts most (Region 1: high feature importance and high EMD). Fig. 5a shows the direction, which surprises many readers: the generated void fraction *falls* as the target rises (median ≈ 0.73 at 10 g/L, ≈ 0.49 at 20 g/L, ≈ 0.28 at 30 g/L). Volumetric capacity counts molecules per litre of crystal, so the model moves towards denser frameworks with small pores rather than the emptiest ones.

> 📖 **Textbook link.** Pore-size and surface-area concepts: Rouquerol, Rouquerol, Sing, Llewellyn & Maurin, *Adsorption by Powders and Porous Solids* (Academic Press, 2nd ed. 2014), the chapters on surface area and pore size.

## 2.4 Standardisation, and the 27 constant columns

Descriptors live on wildly different scales (`cv` ~ 10⁴ Å³, `vf` ∈ [0, 1]). Before any network sees them, each column is z-scored with the training mean and standard deviation:

```
x_scaled = (x − mean) / (std + eps),     eps = 1e-6
```

Look at `src/egmof/desc2mof/data/std_all.csv` and you will find **27 descriptor columns whose std is exactly 0**: all the depth-0 difference RACs (`D_*-*-0-all`, which are zero by definition, see §2.1), all identity difference RACs (`D_*-I-*`, since `1 − 1 = 0`), and `mc-I-0-all` (≡ 1 because of the averaging noted in §2.1). For these columns the formula becomes `(x − mean) / 1e-6`: any deviation of 10⁻⁶ turns into a z-score of 1. Two consequences:

* `eps` is not decoration. Without it these columns would be `0/0 = NaN`.
* Any re-implementation must use *the same* formula. The original Rust engine replaced `std ≈ 0` by 1 and dropped `eps`, so on these 27 columns it fed Desc2MOF different numbers from Python. Chapter 7 shows the fix, and `egmof-rs/src/metadata.rs` now documents, line by line, which Python scaler each formula mirrors. (Python's own scalers are not even symmetric: `desc2mof.dataset.Scaler.decode` multiplies by `std` *without* `eps`, while `prop2desc.utils.Scaler.decode` uses `std + eps`.)

> 📖 **Textbook link.** Feature scaling and why it helps optimisation: Goodfellow, Bengio & Courville, *Deep Learning* (MIT Press, 2016), Ch. 8 "Optimization for Training Deep Models"; James *et al.*, *An Introduction to Statistical Learning* (2nd ed., 2021), Ch. 6 and Ch. 12 on standardising predictors.

## 2.5 What the descriptor cannot see

Different MOFs can share nearly the same 183-vector (a many-to-one map), which is why Desc2MOF returns several beams and MOF2Desc is used to pick the one that maps back closest (Chapter 5). RACs are also graph-based, so they are blind to 3-D conformational details that the pore descriptors only partly recover.

## Exercises

1. Extend the worked example with a hydrogen on the carbon (χ(H) = 2.20) and compute `P_3(S={Zn}, χ)` and `D_3`.
2. Show that `P_d(S, I)` (identity property) counts the atoms at distance `d` from the scope. What is `mc-I-1-all` for an octahedral metal?
3. Using `std_all.csv`, list the zero-std columns and check that each is either a `D_*-0`, a `D_*-I-*`, or `mc-I-0`.
4. *(Numerics)* A generated descriptor differs from the training mean by 3×10⁻⁶ in `D_mc-chi-0-all`. What z-score does Python feed to Desc2MOF? What did the old Rust code feed?

<details><summary>Answers</summary>

1. `P_3 = 1.65 × 2.20 = 3.63`, `D_3 = 1.65 − 2.20 = −0.55`.
2. With `p = 1`, `P_d` is the number of pairs at distance `d`; for one metal with six bonded atoms, `mc-I-1-all = 6`.
4. Python: `3e-6 / 1e-6 = 3.0`. Old Rust: `3e-6 / 1 = 3e-6`.
</details>
