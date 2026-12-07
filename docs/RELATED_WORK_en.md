# EGMOF: Related Work and Ecosystem

> This document places EGMOF in the wider landscape of MOF generation and inverse design: related methods, metric definitions, datasets, evaluation tools, the software tool chain and the evaluation context. Every entry carries its source. Verified on 2026-12-06.
>
> The main README says *what* EGMOF is and how to use it, the [study guide](guide/README.md) says *why*, and this document says *what it is compared with, where the data come from and how to read the numbers*. 中文: [RELATED_WORK.md](RELATED_WORK.md)

## 1. Paper, data and versions

| Item | Content |
| --- | --- |
| Published version | Han, S., Kang, Y., Bae, T. *et al.* EGMOF: efficient generation of metal-organic frameworks using a hybrid diffusion-transformer architecture. *Nat. Commun.* (2026). [10.1038/s41467-026-79640-0](https://doi.org/10.1038/s41467-026-79640-0). Received 23 Jun 2026, accepted 23 Oct 2026, published 28 Nov 2026; open access, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| Preprint | [arXiv:2511.03122](https://arxiv.org/abs/2511.03122) (v1 5 Nov 2025, v2 10 Apr 2026, v3 19 Apr 2026), same licence |
| Data and weights | [Zenodo 19362907](https://zenodo.org/records/19362907): training data and checkpoints for each module, plus the names and properties of the generated MOFs |
| Upstream code | [Yeonghun1675/EGMOF](https://github.com/Yeonghun1675/EGMOF) (MIT) |

The two abstracts differ slightly. arXiv v3 says "94% validity and 91% hit rate"; the published version says "94% structure validity and 90% hit rate" and drops the sentence about improving on existing methods by 39% and 29%. The body text (arXiv v3, page 10) says that EGMOF averaged 94% validity and 91% hit rate, "compared with the best previous models, 39% validity and 29% hit rate for the genetic algorithm". That sentence is ambiguous: reading the curves in Figure 3, the genetic algorithm (GA) reaches roughly 63–71% validity and 51–84% hit rate, averaging about 67% and 70% over the five dataset sizes, so 94/67 ≈ +39% and 91/70 ≈ +29%. The 39% and 29% therefore look like relative improvements over the GA, not percentage points. This is my own arithmetic from the figure; the paper gives no formula.

## 2. Related work: generation and inverse design of MOFs

| Method | Generates | Reference | Approach | Conditioning | Training data | Comparable metric (own definition) | Code |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOFid / MOFkey | String identifier (not a generator) | Bucior *et al.* 2019, *Cryst. Growth Des.* 19, 6682, [10.1021/acs.cgd.9b01050](https://doi.org/10.1021/acs.cgd.9b01050) | Splits a MOF into node SMILES, linker and topology | — | — | — | [snurr-group/mofid](https://github.com/snurr-group/mofid) |
| hMOF | Enumerated library | Wilmer *et al.* 2012, *Nat. Chem.* 4, 83, [10.1038/nchem.1192](https://doi.org/10.1038/nchem.1192) | Building blocks enumerated on nets | — | 137,953 (MOFX-DB) | — | — |
| ToBaCCo | Template enumeration | Colón, Gómez-Gualdrón & Snurr 2017, *Cryst. Growth Des.* 17, 5801, [10.1021/acs.cgd.7b00848](https://doi.org/10.1021/acs.cgd.7b00848) | Topology templates plus automated building-block assembly | Fixed topology | 13,512 | — | [tobacco_3.0](https://github.com/tobacco-mofs/tobacco_3.0) |
| SmVAE | Building-block strings | Yao *et al.* 2021, *Nat. Mach. Intell.* 3, 76 | Supramolecular VAE over nodes, edges and nets | Latent space plus a property predictor (CO₂) | RFcode library (size unverified) | 61.5% chemically valid (compatibility check) | — |
| ChatMOF | MOFid strings | Kang & Kim 2024, *Nat. Commun.* 15, 4705, [10.1038/s41467-024-48998-4](https://doi.org/10.1038/s41467-024-48998-4) | LLM agent with a toolkit and an evaluator | Natural language | CoRE MOF, QMOF | 87.5% task accuracy (LLM-judged) | [yeonghun1675/chatmof](https://github.com/yeonghun1675/chatmof) |
| MOFDiff | Coarse-grained 3D graph | Fu, Xie, Rosen, Jaakkola & Smith, ICLR 2024, [arXiv:2310.10732](https://arxiv.org/abs/2310.10732) | SE(3)-equivariant diffusion over building-block coordinates and identities | Gradient optimisation in latent space (CO₂ working capacity) | BW-DB ~325,000 | ~30% novel and chemically valid (review figure) | [microsoft/MOFDiff](https://github.com/microsoft/MOFDiff) |
| MOFFlow / MOFFlow-2 | Structure prediction / blocks plus 3D framework | Kim *et al.*, NeurIPS 2024, [arXiv:2410.17270](https://arxiv.org/abs/2410.17270); NeurIPS 2025, [arXiv:2505.17914](https://arxiv.org/abs/2505.17914) | Riemannian flow matching (rigid-body SE(3) and lattice); the second version adds autoregressive SMILES | Given building blocks / unconditional | — | Match rate, RMSD (not validity) | [nayoung10/MOFFlow](https://github.com/nayoung10/MOFFlow) |
| MOFFUSION | All-atom (via SDF decoding) | Park, Lee & Kim, *Nat. Commun.* 16, 34 (2025), [10.1038/s41467-024-55390-9](https://doi.org/10.1038/s41467-024-55390-9) | Voxel latent diffusion with a VQ-VAE and a 3D U-Net | Classifier-free guidance: numeric, categorical, text | "Thousands" | 81.7% structure validity (own definition) | [parkjunkil/MOFFUSION](https://github.com/parkjunkil/MOFFUSION) |
| GHP-MOFassemble | Linkers to MOFs | Park *et al.* 2024, *Commun. Chem.*, [10.1038/s42004-023-01090-2](https://doi.org/10.1038/s42004-023-01090-2) | Fine-tuned DiffLinker plus rule-based assembly | Fragments from high-performing MOFs, screened for CO₂ | 540 fragments → 12,305 linkers → ~120,000 MOFs | No comparable validity | — |
| DiffLinker | Linkers | Igashov *et al.* 2024, *Nat. Mach. Intell.* 6, 417, [10.1038/s42256-024-00815-9](https://doi.org/10.1038/s42256-024-00815-9) | E(3)-equivariant conditional diffusion | Input fragment point clouds | — | — | [igashov/DiffLinker](https://github.com/igashov/DiffLinker) |
| BBA MOF Diffusion | All-atom building blocks plus net | Duan, Nandy *et al.* 2025, [arXiv:2505.08531](https://arxiv.org/abs/2505.08531) | Object-aware SE(3)-equivariant diffusion | Topology conditioning built in | CoRE MOF | High geometric validity and novelty (no percentage in the abstract) | — |
| MOFGen | Composition to structure | Inizan *et al.* 2025, [arXiv:2504.14110](https://arxiv.org/abs/2504.14110); *Nat. Comput. Sci.* 2026, [10.1038/s43588-026-01058-x](https://doi.org/10.1038/s43588-026-01058-x) | Multi-agent: an LLM proposes a composition, diffusion builds the structure, quantum chemistry filters | Composition plus synthesizability rules | All experimental MOFs and computational databases | Five MOFs synthesised | [tjaffrel/mofgen](https://github.com/tjaffrel/mofgen) |
| MOFA | Linkers plus workflow | Yan *et al.* 2025, [arXiv:2501.10651](https://arxiv.org/abs/2501.10651) | MOFLinker, automated assembly, high-throughput screening and online retraining | CO₂ adsorption reward | hMOF (137,652) | Top-decile CO₂ uptake | — |
| MOFGPT | MOFid strings | Badrinarayanan *et al.* 2025, *J. Chem. Inf. Model.* 65, 9049, [10.1021/acs.jcim.5c01625](https://doi.org/10.1021/acs.jcim.5c01625) | GPT-style language model with reinforcement learning | Property reward | hMOF and CoRE derivatives | Unverified | [srivathsanb14/MOFGPT](https://github.com/srivathsanb14/MOFGPT) |
| Mofasa | All-atom | Šimkus *et al.* Dec 2025, [arXiv:2512.01756](https://arxiv.org/abs/2512.01756) | All-atom latent diffusion (positions, atom types, lattice) | Unconditional | QMOF | 52.9% validity (QMOF, MOFChecker) | — |
| AtomMOF | All-atom (with adsorbates) | Kim *et al.* 2026, [arXiv:2602.07351](https://arxiv.org/abs/2602.07351) | All-atom diffusion transformer | Building-block graphs plus adsorbate | BW-DB | Match rate +35%, RMSD −32.6% | [nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF) |
| PRO-MOF | Coarse-grained plus 3D | Liu, Fei & Huang, ICLR 2026 | Hierarchical reinforcement learning: a high-level block policy and a low-level flow-matching policy | CO₂ working capacity, pore diameter | — | Success rate against diffusion and GA baselines | — |
| LEGO-MOF | Linker latent space plus framework | [arXiv:2604.13520](https://arxiv.org/abs/2604.13520) | SE(3)-equivariant LinkerVAE with latent diffusion and rigid-body assembly | Target-driven latent manipulation | — | Linker-validity metrics | — |
| LEMO Agent | MOFid strings | Hu *et al.* Jul 2026, [arXiv:2607.10559](https://arxiv.org/abs/2607.10559) | LLM agent: generate, validate, evaluate, remember | CH₄/N₂ and CO₂/N₂ separation | CoRE, QMOF | Enrichment of high-performing candidates | — |
| GLASS | All-atom | [arXiv:2609.37158](https://arxiv.org/abs/2609.37158) | Permutation-invariant global latent with slot decoding and flow matching | Unconditional | QMOF150 | Approaches the raw structural validity of the training data | — |
| AnchorPose | Meso-grained poses | [arXiv:2610.05843](https://arxiv.org/abs/2610.05843) | Bayesian flow networks | Structure-prediction conditioning | AtomMOF benchmark (199,406 training) | Match rate | — |
| CoFi-MOF | SDF latent plus framework | [arXiv:2611.35743](https://arxiv.org/abs/2611.35743) | Pore-diameter-conditioned periodic U-DiT with topology-aware realisation and linker editing | Pore diameter | Mixed corpus | Unverified | — |
| MOFreinforce | SELFIES linkers plus topology | Kang group, 2023 | Reinforcement learning with PORMAKE assembly | CO₂ heat of adsorption, selectivity | ~650,000 PORMAKE MOFs | Success rate from a predictor | [hspark1212/MOFreinforce](https://github.com/hspark1212/MOFreinforce) |
| SymmCD (not MOF-specific) | Inorganic crystals | Levy *et al.*, ICLR 2025, [arXiv:2502.03638](https://arxiv.org/abs/2502.03638) | Symmetry-preserving crystal diffusion | Unconditional | MP-20 | Crystal validity | [sibasmarak/SymmCD](https://github.com/sibasmarak/SymmCD) |
| MatInvent (not MOF-specific) | Inorganic crystals | Chen, Guo, Fako & Schwaller 2026, *Nat. Mach. Intell.* 8, 1812, [10.1038/s42256-026-01334-5](https://doi.org/10.1038/s42256-026-01334-5) | Reinforcement-learning fine-tuning of a diffusion model | Property reward | — | 43 vs 11 band-gap candidates (MatterGen) | Zenodo checkpoints |

Three things are worth remembering from this table.

First, there are roughly three routes: strings or building-block sequences (SmVAE, ChatMOF, MOFGPT, MOFreinforce, LEMO Agent, and EGMOF); coarse-grained or voxel 3D generation (MOFDiff, MOFFUSION, PRO-MOF, MOFFlow-2); and all-atom generation (BBA, Mofasa, AtomMOF, GLASS, CoFi-MOF, with DiffLinker at the linker level). EGMOF belongs to the first route, but hands the property-to-descriptor step to a separate diffusion model, so only `Prop2Desc` is retrained for a new property.

Second, EGMOF's comparison set is narrow. The paper compares only against MOFDiff, MOFFUSION and a MOFNET-based genetic algorithm; BBA, Mofasa, PRO-MOF, MOFGen, MOFGPT, LEGO-MOF and LEMO Agent are not in it. Any "state-of-the-art" reading should be scoped to those three baselines.

Third, experimental synthesis is a separate axis. Both BBA and MOFGen report synthesising new MOFs; EGMOF does not. MOFFUSION is the closest precedent for property-conditioned generation (numeric, categorical and text conditioning, 81.7% validity); what sets EGMOF apart is small-data operation (1,000 samples) and breadth across 29 property tasks, not absolute validity.

## 3. How the metrics are defined

| Metric | Source | Definition |
| --- | --- | --- |
| EGMOF structure validity | Paper body | Fraction of structures that PORMAKE can assemble and that complete geometry optimisation |
| EGMOF hit rate (ε = 1σ) | Paper body | Fraction of generated structures whose predicted property falls within ±1σ of the target, with σ taken from the training set |
| MOFDiff validity | [arXiv:2310.10732](https://arxiv.org/abs/2310.10732) | Matched connection points, force-field relaxation convergence and MOFChecker validity all satisfied; also Match and VNU |
| Novelty / uniqueness | [10.1021/acs.cgd.9b01050](https://doi.org/10.1021/acs.cgd.9b01050) | Novel if the MOFid is absent from the training set; unique after MOFid de-duplication |
| MOFFUSION 81.7% | [10.1038/s41467-024-55390-9](https://doi.org/10.1038/s41467-024-55390-9) | That paper's own "structure validity" |
| ChatMOF 87.5% | [10.1038/s41467-024-48998-4](https://doi.org/10.1038/s41467-024-48998-4) | LLM-judged task accuracy |
| SmVAE 61.5% | *Nat. Mach. Intell.* 3, 76 (2021) | Building-block compatibility check |
| Mofasa 52.9% | [arXiv:2512.01756](https://arxiv.org/abs/2512.01756) | MOFChecker verdict |

These numbers cannot be ranked in a single table. EGMOF's validity only requires assembly and optimisation, without the chemical checks of MOFChecker or MOSAEC; the paper reports chemical and structural validity separately with those two tools.

## 4. Datasets

| Dataset | Contents | Size | Licence | Entry point |
| --- | --- | --- | --- | --- |
| CoRE MOF 2019 | Experimental CIFs (solvent-processed, ASR/FSR) | Current v2.0.1: CR 10,367, NCR 8,714; the v1 ASR count of 10,143 is the number EGMOF cites | CC BY 4.0 (CSD-derived CIFs remain under CSD terms) | [Zenodo 14184621](https://zenodo.org/records/14184621); [10.1021/acs.jced.9b00835](https://doi.org/10.1021/acs.jced.9b00835) |
| CoRE MOF 2024 | Experimental CIFs (SI, CSD-modified, CSD-unmodified) | Full database 40,837; SI subset 8,300 | CC BY 4.0; CSD subsets need a CCDC account or licence | [Zenodo 15055758](https://zenodo.org/records/15055758); [10.1016/j.matt.2025.102140](https://doi.org/10.1016/j.matt.2025.102140) |
| CoRE MOF 2025 | Experimental CIFs (including reports from Jan 2024 to Feb 2025) | Full database 43,439; SI subset 9,256 | CC BY 4.0 | [Zenodo 15621349](https://zenodo.org/records/15621349) |
| QMOF | DFT-relaxed MOFs and coordination polymers | v1 14,204; now "20,000+"; EGMOF uses 20,373 | CC BY 4.0 | [Figshare](https://figshare.com/articles/dataset/QMOF_Database/13147324); [10.1016/j.matt.2021.02.015](https://doi.org/10.1016/j.matt.2021.02.015) |
| hMOF | Hypothetical MOFs | 137,953 (MOFX-DB); EGMOF states 137,652 | Bulk-reuse licence unverified | [MOFX-DB](https://mof.tech.northwestern.edu/databases); [10.1038/nchem.1192](https://doi.org/10.1038/nchem.1192) |
| ToBaCCo | Template-generated hypothetical MOFs | 13,512 (original paper); 13,511 (MOFX-DB) | Unverified | [tobacco_3.0](https://github.com/tobacco-mofs/tobacco_3.0); [10.1021/acs.cgd.7b00848](https://doi.org/10.1021/acs.cgd.7b00848) |
| L2M3 text-mined set | Experimental synthesis conditions and properties mined from more than 40,000 papers | 39,476 papers; 32 properties, 21 synthesis-condition categories | Code MIT; data terms unverified | [Yeonghun1675/L2M3](https://github.com/Yeonghun1675/L2M3); [10.1021/jacs.4c11085](https://doi.org/10.1021/jacs.4c11085) |
| MOFSimplify | Literature-mined stability labels | 2,179 solvent-removal and 3,132 thermal-stability entries | Data terms unverified | [Zenodo 5737968](https://zenodo.org/records/5737968); [10.1038/s41597-022-01181-0](https://doi.org/10.1038/s41597-022-01181-0) |
| MOFX-DB / mofdb | Computed adsorption isotherms and textural properties | More than 160,000 MOFs, 286 zeolites, 7 adsorbates, over 3 million adsorption points | Code MIT | [mof.tech.northwestern.edu](https://mof.tech.northwestern.edu); [10.1021/acs.jced.2c00583](https://doi.org/10.1021/acs.jced.2c00583) |
| PORMAKE library | Topology and building-block library; EGMOF uses it to generate about 500,000 hypothetical MOFs for pretraining `Desc2MOF` | — | MIT | [Sangwon91/PORMAKE](https://github.com/Sangwon91/PORMAKE); [10.1021/acsami.1c02471](https://doi.org/10.1021/acsami.1c02471) |

EGMOF's 29 property datasets come from five sources: PORMAKE, 2 (H₂ uptake at 77 K and 1 bar, H₂ diffusivity); hMOF, 16 (CO₂ at 298 K and 0.5–2.5 bar; H₂ at 77 K and 2–100 bar; Kr and Xe at 273 K and 1–10 bar; CH₄ at 298 K and 0.5–35 bar; N₂ at 298 K and 0.9 bar); CoRE MOF, 6 (Ar, N₂ and O₂ uptake, dilute N₂ and O₂ diffusivity, CO₂ Henry coefficient); QMOF, 3 (band gap, conduction band minimum, valence band maximum); text-mined, 2 (experimental density, thermal stability). The same dataset has different sizes in different sources (the table lists them side by side), so a citation should name the release.

## 5. Evaluation tools and benchmarks

| Tool / benchmark | What it does | Source |
| --- | --- | --- |
| MOFChecker | Duplicate detection, geometric and charge error checking, structure healing | *Digital Discovery* 2025, [10.1039/D5DD00109A](https://doi.org/10.1039/D5DD00109A) |
| MOSAEC | Metal-oxidation-state-based error checker; 96% flag accuracy on 14,796 CoRE structures | *J. Am. Chem. Soc.* 2025, [10.1021/jacs.5c04914](https://doi.org/10.1021/jacs.5c04914) |
| MOFClassifier | Separates computation-ready structures from the rest | *J. Am. Chem. Soc.* 2025 |
| Chen & Manz | Geometry and coordination checks behind the CR and NCR split in CoRE MOF | *RSC Adv.* 2020, [10.1039/D0RA02498H](https://doi.org/10.1039/D0RA02498H) |
| SCScore | Learned synthetic complexity; EGMOF requires SCScore < 4 for new building blocks | *J. Chem. Inf. Model.* 2018, [10.1021/acs.jcim.7b00622](https://doi.org/10.1021/acs.jcim.7b00622) |
| LeMat-GenBench | Unified evaluation of crystal generative models (stability, uniqueness, novelty, validity, diversity, distributional alignment, synthesizability, efficiency) | *npj Comput. Mater.* 2026, [10.1038/s41524-026-02342-0](https://doi.org/10.1038/s41524-026-02342-0); [GitHub](https://github.com/LeMaterial/lemat-genbench) |
| MatBench-Discovery | Thermodynamic-stability F1 and discovery acceleration factor | *Nat. Mach. Intell.* 2025, [10.1038/s42256-025-01055-1](https://doi.org/10.1038/s42256-025-01055-1) |

The last two are inorganic-crystal benchmarks, not MOF-specific benchmarks for conditional generation. MOF generation papers currently define their own metrics, and each of EGMOF's 29 tasks sets its own target points (μ and μ ± σ).

## 6. Tool chain

| Tool | Role in EGMOF | Version (2026-12) | Licence | Entry point |
| --- | --- | --- | --- | --- |
| pymatgen | CIF and structure objects | 2026.10.24 | MIT | [pymatgen.org](https://pymatgen.org/) |
| ASE | Atomic simulation environment and file I/O | 3.30.0 | LGPL-2.1 | [ase-lib.org](https://ase-lib.org/) |
| Zeo++ | Pore diameter, accessible surface area, void fraction; the repository calls the external `zeo` binary and parses its output | 0.3 (2017) | BSD-style | [zeoplusplus.org](http://www.zeoplusplus.org/) |
| pyzeo | Python bindings for Zeo++ (not a direct dependency of the repository) | 0.2.0 | Apache-2.0 | [FAIRmat-NFDI/pyzeo](https://github.com/FAIRmat-NFDI/pyzeo) |
| molSimplify | RAC descriptors and metal-oxo detection | 2.0.0 | GPL-3.0 | [hjkgrp/molSimplify](https://github.com/hjkgrp/molSimplify) |
| RDKit | SELFIES and SMILES parsing, 3D conformers | 2026.9.3 | BSD-3-Clause | [rdkit.org](https://www.rdkit.org/) |
| selfies | SELFIES strings | 2.2.0 | Apache-2.0 | [aspuru-guzik-group/selfies](https://github.com/aspuru-guzik-group/selfies) |
| PORMAKE | Topology plus building blocks to CIF | 0.2.3 | MIT | [Sangwon91/PORMAKE](https://github.com/Sangwon91/PORMAKE) |
| xTB | Semi-empirical optimisation of new building blocks; `make_bbs.py` downloads it on demand | 6.7.1 | Unverified | [grimme-lab/xtb](https://github.com/grimme-lab/xtb) |
| PyTorch | Diffusion model and transformer | 2.15.0 | BSD-3-Clause | [pytorch.org](https://pytorch.org/) |
| Lightning | Training loop | 2.6.6 | Apache-2.0 | [lightning.ai](https://lightning.ai/) |
| Transformers | Transformer components | 5.26.0 | Apache-2.0 | [huggingface.co](https://huggingface.co/docs/transformers/index) |
| scikit-learn | Random-forest property prediction and metrics | 1.9.1 | BSD-3-Clause | [scikit-learn.org](https://scikit-learn.org/) |
| skl2onnx | Random forest to ONNX | 1.20.0 | Apache-2.0 | [onnx.ai/sklearn-onnx](https://onnx.ai/sklearn-onnx/) |
| ONNX Runtime / ort | Inference runtime of `egmof-rs` (Rust `ort` 2.0.0-rc.10, DirectML on Windows) | 1.32.0 | MIT | [onnxruntime.ai](https://onnxruntime.ai/) |
| RASPA2 / RASPA3 | GCMC simulations in the paper; the repository itself contains no GCMC module | 2.0.47 / 3.1.0 | MIT | [iRASPA](https://github.com/iRASPA) |

Version numbers were read from each project's release page or PyPI (checked 2026-12).

There is no RASPA or GCMC code in the repository: adsorption properties are evaluated in-repo by a random-forest surrogate, and RASPA is the ground-truth engine used in the paper and for external validation. A few licences deserve attention: molSimplify is GPL-3.0, mofid is GPL-2.0, OpenBabel is GPL-2.0 and ASE is LGPL-2.1; CCDC's CSD data (especially CSD-Materials) requires a paid subscription, and ToposPro is commercial. The repository is MIT-licensed, and calling these tools does not change the licence of the repository's own code, but distributing a binary that bundles them carries copyleft obligations. For topology analysis the options include RCSR (about 3,100 named periodic nets), CrystalNets.jl (1.2.0, MIT), Systre (shipped with Gavrog, not updated since 2019) and TopCryst (a free web service).

## 7. Evaluation context: hydrogen storage targets, capacity definitions and simulation

The US Department of Energy (DOE) targets for onboard hydrogen storage in light-duty vehicles are stated for the complete system and as usable capacity:

| Target year | Gravimetric (wt% H₂) | Volumetric (g H₂/L) |
| --- | --- | --- |
| 2020 | 4.5 (1.5 kWh/kg) | 30 (1.0 kWh/L) |
| 2025 | 5.5 (1.8 kWh/kg) | 40 (1.3 kWh/L) |
| Ultimate (around 2050) | 6.5 (2.2 kWh/kg) | 50 (1.7 kWh/L) |

Source: [DOE Technical Targets for Onboard Hydrogen Storage for Light-Duty Vehicles](https://www.energy.gov/cmei/fuels/doe-technical-targets-onboard-hydrogen-storage-light-duty-vehicles) (page last updated 26 Dec 2019).

These values include the tank, valves, piping, insulation and all balance-of-plant components, and must be met at the end of service life. The 2017 revision lowered the ultimate target from 7.5 wt% and 70 g/L, and the older table is still circulating. EGMOF's volumetric uptake at 77 K and 5 bar (g/L) is a material-level quantity and cannot be compared directly with the table; the paper itself notes that the condition corresponds to the 5–100 bar working-capacity window for onboard storage.

The capacity definitions should be kept apart: excess (Gibbs surface excess, what instruments measure directly), absolute (excess plus the gas in the adsorption-phase volume), total (all gas in the pore volume), and usable or working (what can be delivered between the charged and discharged states; for adsorbents commonly 100 bar charged to 5 bar discharged). The DOE targets refer to system-level usable capacity. Source: Roy & Kondo, *Sci. Technol. Adv. Mater.* 27(1), 2722037 (2026), [PMC13757822](https://pmc.ncbi.nlm.nih.gov/articles/PMC13757822/).

GCMC is the standard route to adsorption simulations in MOFs, and RASPA is the de facto code. Framework Lennard-Jones parameters usually come from UFF or DREIDING, with a pseudo-Feynman-Hibbs correction for H₂. Known limitations: partial-charge assignment is the dominant source of uncertainty, open metal sites are poorly described, and framework flexibility is usually neglected. Sources: Rahbari *et al.*, *Chem. Rev.* 125, 11878 (2025), [PMC12746421](https://pmc.ncbi.nlm.nih.gov/articles/PMC12746421/); *Energy Environ. Sci.* 2023, [d3ee00858d](https://pubs.rsc.org/en/content/articlehtml/2023/ee/d3ee00858d).

Other application metrics commonly targeted by MOF inverse-design papers: CO₂ working capacity (flue gas CO₂/N₂ = 0.15/0.85 at 298 K and 1 bar; a common threshold is >2 mmol/g with CO₂/N₂ selectivity >50, benchmarked against zeolite 13X), atmospheric water harvesting (MOF-801) and CH₄ storage (charged at 35 or 65 bar, discharged at 5 bar). For synthesizability, MOFSimplify returns a 0–1 stability score and EGMOF requires SCScore < 4 for new building blocks; reviews note that there is still no agreed definition of "synthesisable" ([10.1038/s41467-025-59952-3](https://doi.org/10.1038/s41467-025-59952-3)).

## 8. Further reading

- Duan, C. *et al.* The rise of generative AI for metal-organic framework design and synthesis. *Matter* 9(5), 102748 (2026). [10.1016/j.matt.2026.102748](https://doi.org/10.1016/j.matt.2026.102748); [arXiv:2508.13197](https://arxiv.org/abs/2508.13197)
- Machine learning to design metal–organic frameworks: progress and challenges from a data efficiency perspective. *Mater. Horiz.* 13, 1694–1715 (2026). [10.1039/D5MH01467K](https://doi.org/10.1039/D5MH01467K)
- Xie *et al.* *Digital Discovery* (2025). [10.1039/D5DD00221D](https://doi.org/10.1039/D5DD00221D) (training-set sizes and metrics per method)
- Cleeton, C. & Sarkisov, L. *Nat. Commun.* 16, 4806 (2025). [10.1038/s41467-025-59952-3](https://doi.org/10.1038/s41467-025-59952-3) (limits of validity and uniqueness metrics, and the synthesizability question)
- Moosavi, S. M. *et al.* *Nat. Commun.* 11, 4068 (2020). [10.1038/s41467-020-17701-0](https://doi.org/10.1038/s41467-020-17701-0) (RACs and MOF descriptors)
- Roy & Kondo, Counting hydrogen in porous adsorbents. *Sci. Technol. Adv. Mater.* 27(1), 2722037 (2026). [PMC13757822](https://pmc.ncbi.nlm.nih.gov/articles/PMC13757822/)
- Rahbari *et al.*, Molecular Simulation of Hydrogen Systems. *Chem. Rev.* 125, 11878 (2025). [PMC12746421](https://pmc.ncbi.nlm.nih.gov/articles/PMC12746421/)
