# Reading 25 g/L from a crystal cell

[中文](structure-and-adsorption.md) · [Study guide](README.md) · [Project README](../../README_en.md)

In Fig. 2b, EGMOF-Gen5 targets 25 g/L and the authors obtain 25.03 g/L by GCMC. What is counted, which volume goes in the denominator, and where does a model enter the result? We work through the units using a **different** crystal shipped in the repository, `srs+N298+E0`, then return to Figs. 2 and 5. [Preprint v3](https://arxiv.org/pdf/2511.03122v3) · [Example CIF](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

## Two coordination numbers in the same structure

In the first 25 lines of the CIF, each of eight nodes carries the three-connected building block N298. Each edge has two endpoints, giving $8\times3/2=12$ topological edges per periodic cell. The file lists edges 8 through 19 and assigns `None` to each. Here `E0` means that no extra building block is inserted on those edges. Three counts the **neighbouring building blocks connected to a given block**. [Construction record](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

Now find Cu0 in the `_geom_bond_distance` table. Three nitrogen donors lie at 2.119, 2.025 and 2.031 Å, and two chlorides at 2.306 and 2.465 Å. This copper has **five directly bonded neighbours**. Contracting a building block to a vertex removes its internal atoms and bonds from the underlying net. Passing a three-connected slot check leaves the local Cu geometry and the exposure of an adsorption site to be assessed from atomic coordinates. [Slot validation in `is_valid`](../../src/egmof/desc2mof/utils.py) · [Periodic assembly in `name_to_mof`](../../src/egmof/builder/build_MOFs.py)

## The denominator of a volumetric loading

Write the lattice vectors as the columns of $A=[\mathbf a,\mathbf b,\mathbf c]$. The cell lengths and angles determine the metric tensor $G=A^\mathsf{T}A$, with entries such as $G_{12}=ab\cos\gamma$. The volume is $V=|\det A|=\sqrt{\det G}$. Expanding gives

$$
V=abc\sqrt{1+2\cos\alpha\cos\beta\cos\gamma-\cos^2\alpha-\cos^2\beta-\cos^2\gamma}.
$$

The example has edges 32.021, 33.577 and 23.700 Å and angles 115.253°, 89.980° and 90.143°, giving **23,046.23 Å³**. Simply multiplying the edges would yield 25,481.51 Å³ and underestimate a volumetric loading by about 9.6%. The CIF uses P1 symmetry, so its atom list describes a complete cell. Summing standard atomic weights over 120 C, 96 H, 24 N, 16 Cl and 8 Cu gives 2,949.824 g per mole of cells. Dividing the mass per cell by its volume gives a framework density of 0.2125 g/cm³. [Lattice parameters and atomic sites](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

Let $\langle N\rangle$ count hydrogen molecules **per unit cell** on average, $M$ be the H₂ molar mass and $N_A$ the Avogadro constant. Each molecule has mass $M/N_A$ and one Å³ equals $10^{-27}$ L, giving the absolute volumetric loading

$$
q_V=\frac{\langle N\rangle M}{N_A\,V_{\mathrm{cell}}\,10^{-27}}
\quad(\mathrm{g/L}), \qquad V_{\mathrm{cell}}\ \text{in cubic angstroms}.
$$

One molecule per cell on average contributes 0.14526 g/L in this example. A hypothetical absolute loading of 25.00 g/L would require **172.11 H₂ molecules per cell**. This unit conversion specifies a target. Whether this framework reaches it at 77 K and 5 bar requires an independent adsorption calculation. For a simulation box containing $m$ cells, divide the box population by $m$ before using the cell volume, or use the box population with the box volume. A deliverable capacity requires two operating states. An excess adsorption also requires a bulk-gas reference and an explicit reference volume.

Run this standard-library example from the repository root to reproduce both numbers.

```python
from math import cos, prod, radians, sqrt
from pathlib import Path

cif = Path("src/egmof/builder/examples/cifs/srs+N298+E0.cif")
fields = dict(line.split() for line in cif.read_text().splitlines()
              if line.startswith(("_cell_length_", "_cell_angle_")))
edges = [float(fields["_cell_length_" + k]) for k in "abc"]
angles = [float(fields["_cell_angle_" + k]) for k in ("alpha", "beta", "gamma")]
u, v, w = (cos(radians(angle)) for angle in angles)
volume = prod(edges) * sqrt(1 + 2*u*v*w - u*u - v*v - w*w)
hydrogen_per_cell = 25.0 * volume * 1e-27 * 6.02214076e23 / 2.016
print(f"{volume:.2f} Å³, {hydrogen_per_cell:.2f} H₂/cell")
```

## From pore geometry to an ensemble average

For a given crystal, `vf` measures the fraction of volume accessible to a specified probe, and `sa` the accessible surface area per crystal volume (m²/cm³). The extractor uses a 1.2 Å probe radius for these two quantities. `di` measures the largest included sphere, while `df` describes the largest sphere that can move along a traversing path. A broad chamber behind a narrow window can therefore have both a large `di` and a small `df`. [Geometry extractor](../../src/egmof/descriptors/get_all_descriptors.py) · [`sa` field and units](../../src/egmof/descriptors/zeo_output.py)

![Free-sphere and cavity diameters from the eight bundled Zeo++ calculations](../illustrations/pore-windows.png)

**Match the crystal geometry before comparing columns.** The plot reads the eight `.res` files in `descriptors/cif_opt/`. For `srs+N298+E0`, the accompanying surface-area file reports a cell volume of **17,704.8 Å³**. The builder CIF used above has the same recipe but a volume of **23,046.23 Å³**. Use the volume of the geometry on which the particle count was obtained. [Geometry used for pore analysis](../../src/egmof/descriptors/cif_opt/srs+N298+E0.cif) · [Zeo++ volume record](../../src/egmof/descriptors/cif_opt/srs+N298+E0.sa)

Geometry describes available space. Thermodynamics also weighs the environments a molecule encounters. Consider a dilute gas in a rigid host with independent guests. In a simplified model with orientation omitted, a molecule at $\mathbf r$ experiences the framework potential $U(\mathbf r)$. Writing $\beta=1/(k_BT)$, its configurational integral is $Q_1=\int_V e^{-\beta U(\mathbf r)}\,d\mathbf r$. Let the activity density $z$ have units of inverse volume. Summing over particle number gives the grand partition function and mean population,

$$
\Xi=\sum_{N=0}^{\infty}\frac{(zQ_1)^N}{N!}=e^{zQ_1},
\qquad
\langle N\rangle=z\,\frac{\partial\ln\Xi}{\partial z}=zQ_1 .
$$

Hard repulsion suppresses the integral locally. In attractive regions near a pore wall, $U<0$ and a given volume contributes more. Two pores with the same `vf` can have different dilute uptake because the metal sites, linkers and separations between opposing walls change $U$. Guest–guest interactions at higher loading break the independent-particle factorization.

For the v3 paper's H₂ validation, the authors relaxed assembled frameworks with UFF, then used RASPA GCMC with a low-temperature quantum correction to the H₂ model. The reservoir sets the chemical potential at 77 K and 5 bar. The particle count fluctuates at fixed volume and temperature, with 5,000 initialization cycles followed by 10,000 production cycles. In the repository, `sk_predict` supplies a separate descriptor-based surrogate estimate. A reported uptake needs its evaluation method alongside the value. [Preprint v3, molecular simulation methods](https://arxiv.org/pdf/2511.03122v3#page=26) · [Property prediction code](../../src/egmof/generate.py)

## Reading Fig. 2 at two scales

![Figure 2. Hydrogen uptake distributions at different targets on the left, and six periodic structures with their GCMC results on the right.](../figures/fig2_h2_conditional_generation.png)

*Figure 2, Han, Kang et al., EGMOF. Original figure as supplied in this repository. [Preprint v3](https://arxiv.org/abs/2511.03122v3) · [Journal article](https://doi.org/10.1038/s41467-026-79640-0) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

Choose a target row in (a) and compare the median along the **horizontal axis** with that target. The dark interval covers the middle 50% of the group. Increasing the target shifts the center to the right, with a spread remaining at each setting. In (b), Gen5 gives a single absolute error of $|25.03-25.00|=0.03$ g/L. Computing a batch mean absolute error requires the values for the entire evaluated batch. [Figure 2 and its experimental context](https://arxiv.org/pdf/2511.03122v3#page=9)

Record the numbers attempted, evaluated and within the stated target tolerance. For an **illustrative** batch, suppose 100 attempts yield 80 evaluable frameworks, of which 60 fall in the window. The conditional hit rate is 60/80 = 75%, while the yield of hits per attempt is 60/100 = 60%. They obey $P(\text{evaluable and hit})=P(\text{evaluable})P(\text{hit}\mid\text{evaluable})$. If a subset is sent to GCMC, its selection rule identifies the population that the measured rate describes.

## Which feature moves in Fig. 5?

![Figure 5. Void-fraction and metal-centred descriptor distributions for uptake and band gap above, feature importance versus distribution shift below.](../figures/fig5_descriptor_distributions_emd.png)

*Figure 5, Han, Kang et al., EGMOF. Original figure as supplied in this repository. [Preprint v3](https://arxiv.org/abs/2511.03122v3) · [Journal article](https://doi.org/10.1038/s41467-026-79640-0) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

In (a), the center of the `vf` distribution falls as the H₂ target rises from 10 to 20 to 30 g/L. The metal-centred electronegativity RAC `mc-chi-0-all` shifts less. In (b), the metal-environment descriptor shows a clearer change across band-gap targets. H₂ adsorption samples accessible pore space and wall potentials. A band gap measures an energy separation between occupied and unoccupied electronic states. Metal and ligand contributions to these states change with local chemistry. RACs summarize graph neighbourhoods and can act as predictors of these changes. Calculating electronic energy levels requires an electronic-structure model. [Ordered descriptor names](../../src/egmof/data/descriptor_name.json) · [Descriptor chapter](en/02-descriptors.md)

For (c,d), read the logarithmic feature-importance axis, then the vertical Earth Mover’s Distance (EMD). The two statistics quantify predictor reliance and distribution shift across targets, respectively. Correlated variables can move together. A test of whether reducing void space raises uptake would need a controlled structural series at common host chemistry, temperature and pressure, followed by an independent uptake calculation. The associations in the panels motivate that experiment. [Figure 5](https://arxiv.org/pdf/2511.03122v3#page=17)
