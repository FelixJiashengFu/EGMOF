# EGMOF 项目架构 · Repository architecture

从一个目标储氢量出发，Python 会先生成浮点描述符，再生成离散词元，最后才有机会得到带原子坐标的 CIF。下图标出每次表示变化由谁负责，以及导出到 Rust 的边界。文末文件树列出本版本仓库的文件，包括测试、数据样例、论文图与网站。

Follow the **representation** through the project: a scalar in physical units becomes a continuous descriptor, then a sequence of integer IDs, then a candidate crystal. The Python and Rust paths share trained networks and vocabulary metadata. Building a periodic structure is a separate step.

## 从调用走到文件 · Follow one request

| 阶段 · Stage | 数据如何变化 · Contract | 代码入口 · Source |
| --- | --- | --- |
| 任务与预处理 · Task | 任务 YAML 决定目标列、扩散模型结构和任务尺度。预训练翻译器有自己的特征顺序和标准化参数。The task scaler and translation scaler belong to different training sets. | [H₂ preset](../config/h2uptake/18463.yaml) · [ordered descriptor names](../src/egmof/data/descriptor_name.json) · [translation statistics](../src/egmof/desc2mof/data) |
| 条件生成 · Sample | `EGMOF.generate` 接收目标；`Prop2Desc.sample` 在描述符轴上降噪，将结果还原到各列原单位。The sampled vector is an intermediate design specification. | [orchestration](../src/egmof/egmof.py) · [sampler](../src/egmof/prop2desc/model.py) · [schedule](../src/egmof/prop2desc/scheduler.py) |
| 翻译 · Decode | `run_desc2mof` 将描述符按翻译器尺度编码，逐 token 展开候选。每条候选记录一套拓扑与构件。One descriptor can produce multiple recipes. | [batched inference](../src/egmof/generate.py) · [beam search](../src/egmof/desc2mof/model.py) · [vocabulary](../src/egmof/desc2mof/data) |
| 语法与评分 · Select | `is_valid` 检查构件分段与连接规则；`MOF2Desc` 回归 183 个分量。有权重时，在有效候选中取最小 WMSE，再应用阈值。The optional forest estimates a property from the returned features. | [grammar](../src/egmof/desc2mof/utils.py) · [regressor](../src/egmof/mof2desc/model/model.py) · [selection](../src/egmof/generate.py) |
| 晶体与孔隙 · Build & measure | `build_cif=True` 进入构件与周期组装路径。可另行对具体 CIF 提取几何量，与序列预测的描述符逐项比较。Adsorption simulation requires its own physical model and state conditions. | [SELFIES to building block](../src/egmof/builder/selfies2bb.py) · [assembly](../src/egmof/builder/build_MOFs.py) · [CIF descriptors](../src/egmof/descriptors/get_all_descriptors.py) |

## Python 与 Rust 的交界 · What crosses the runtime boundary?

```text
training data + task YAML
         │
         ▼
 PyTorch checkpoints ─── scripts/export_onnx.py ───► ONNX graphs + metadata.json
         │                                                    │
         ▼                                                    ▼
 src/egmof/egmof.py                                    egmof-rs/src/main.rs
         │                                                    │
         ├─ Prop2Desc.sample                            diffusion.rs
         ├─ Decoder.generate_beam                       beam.rs
         ├─ is_valid                                    validator.rs
         └─ run_mof2desc_and_select                     wmse.rs
                     │                                        │
                     ▼                                        ▼
           selected Python rows                         Rust inference rows
                     │
                     └─ optional builder ──► CIF ──► geometry analysis
```

**如何验证移植？** 只对比最终 MOF 名称，难以定位分歧发生在哪一层。语法测试把同一批 token ID 送入校验器，对照已提交的 Python 基准。束搜索测试使用 Python 生成的小模型和输入，将 ONNX 运行结果逐条对照。后者需要生成的 fixture 并通过 `EGMOF_PARITY_DIR` 指定目录。

**How is parity tested?** The grammar fixture fixes the token inputs and expected decisions. The beam test also fixes a small network and descriptors. A changed token in the Rust output can then be traced to decoding independently of training or CIF construction. [Fixture generator](../egmof-rs/tests/parity/make_fixtures.py) · [Grammar fixtures](../egmof-rs/tests/data/grammar_golden.json) · [Beam parity test](../egmof-rs/tests/parity.rs)

## 完整文件树 · Complete tracked tree

`checkpoints/` 和本地导出的 ONNX 权重由下载或导出步骤生成。以下清单按 Git 跟踪文件生成。The tree covers versioned files, including bundled crystal examples and both documentation languages. Rebuild the reading pages and inventory with `python3 scripts/build_reading_pages.py` (requires Pandoc 3.x).

<!-- inventory -->

```text
EGMOF/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── egmof-rs.yml
│       └── python-tests.yml
├── config/
│   ├── h2uptake/
│   │   ├── 1000.yaml
│   │   ├── 10000.yaml
│   │   ├── 18463.yaml
│   │   ├── 2200.yaml
│   │   └── 5000.yaml
│   ├── various_dataset/
│   │   ├── 1bar.yaml
│   │   ├── Ar_uptake.yaml
│   │   ├── CarbonDioxide_298_0.5.yaml
│   │   ├── CarbonDioxide_298_2.5.yaml
│   │   ├── Hydrogen_77_100.0.yaml
│   │   ├── Hydrogen_77_2.0.yaml
│   │   ├── Krypton_273_1.0.yaml
│   │   ├── Krypton_273_10.0.yaml
│   │   ├── Krypton_273_5.0.yaml
│   │   ├── Methane_298_0.5.yaml
│   │   ├── Methane_298_0.9.yaml
│   │   ├── Methane_298_2.5.yaml
│   │   ├── Methane_298_35.0.yaml
│   │   ├── Methane_298_4.5.yaml
│   │   ├── N2diffusivity_dilute_log.yaml
│   │   ├── N2uptake.yaml
│   │   ├── Nitrogen_298_0.9.yaml
│   │   ├── O2diffusivity_dilute_log.yaml
│   │   ├── O2uptake.yaml
│   │   ├── Xenon_273_1.0.yaml
│   │   ├── Xenon_273_10.0.yaml
│   │   ├── Xenon_273_5.0.yaml
│   │   ├── bandgap.yaml
│   │   ├── cbm.yaml
│   │   ├── density.yaml
│   │   ├── diffusivity_log.yaml
│   │   ├── henry_co2.yaml
│   │   ├── tsr.yaml
│   │   └── vbm.yaml
│   ├── desc2mof_training_config.yaml
│   ├── mof2desc_training_config.yaml
│   ├── prop2desc_model_config.yaml
│   └── prop2desc_training_config.yaml
├── docs/
│   ├── figures/
│   │   ├── fig1_framework.png
│   │   ├── fig2_h2_conditional_generation.png
│   │   ├── fig3_benchmark_comparison.png
│   │   ├── fig4_diverse_databases.png
│   │   ├── fig5_descriptor_distributions_emd.png
│   │   ├── fig6_guided_decoding.png
│   │   └── fig7_denoising_trajectory.png
│   ├── guide/
│   │   ├── en/
│   │   │   ├── 01-mof-chemistry.md
│   │   │   ├── 02-descriptors.md
│   │   │   ├── 03-diffusion-prop2desc.md
│   │   │   ├── 04-transformer-desc2mof.md
│   │   │   ├── 05-mof2desc-wmse-rf.md
│   │   │   ├── 06-evaluation-adsorption.md
│   │   │   └── 07-rust-engine.md
│   │   ├── zh/
│   │   │   ├── 01-mof-chemistry.md
│   │   │   ├── 02-descriptors.md
│   │   │   ├── 03-diffusion-prop2desc.md
│   │   │   ├── 04-transformer-desc2mof.md
│   │   │   ├── 05-mof2desc-wmse-rf.md
│   │   │   ├── 06-evaluation-adsorption.md
│   │   │   └── 07-rust-engine.md
│   │   ├── README.md
│   │   ├── TEXTBOOKS.md
│   │   ├── model-derivations.md
│   │   ├── model-derivations_en.md
│   │   ├── structure-and-adsorption.md
│   │   └── structure-and-adsorption_en.md
│   ├── illustrations/
│   │   ├── plot_pore_windows.py
│   │   └── pore-windows.png
│   ├── read/
│   │   ├── guide/
│   │   │   ├── en/
│   │   │   │   ├── 01-mof-chemistry.html
│   │   │   │   ├── 02-descriptors.html
│   │   │   │   ├── 03-diffusion-prop2desc.html
│   │   │   │   ├── 04-transformer-desc2mof.html
│   │   │   │   ├── 05-mof2desc-wmse-rf.html
│   │   │   │   ├── 06-evaluation-adsorption.html
│   │   │   │   └── 07-rust-engine.html
│   │   │   ├── zh/
│   │   │   │   ├── 01-mof-chemistry.html
│   │   │   │   ├── 02-descriptors.html
│   │   │   │   ├── 03-diffusion-prop2desc.html
│   │   │   │   ├── 04-transformer-desc2mof.html
│   │   │   │   ├── 05-mof2desc-wmse-rf.html
│   │   │   │   ├── 06-evaluation-adsorption.html
│   │   │   │   └── 07-rust-engine.html
│   │   │   ├── README.html
│   │   │   ├── TEXTBOOKS.html
│   │   │   ├── model-derivations.html
│   │   │   ├── model-derivations_en.html
│   │   │   ├── structure-and-adsorption.html
│   │   │   └── structure-and-adsorption_en.html
│   │   ├── ARCHITECTURE.html
│   │   ├── RELATED_WORK.html
│   │   └── RELATED_WORK_en.html
│   ├── site/
│   │   ├── msw-cell.webp
│   │   ├── reader.js
│   │   └── style.css
│   ├── .nojekyll
│   ├── ARCHITECTURE.md
│   ├── RELATED_WORK.md
│   ├── RELATED_WORK_en.md
│   ├── index.html
│   └── reading.css
├── egmof-rs/
│   ├── src/
│   │   ├── beam.rs
│   │   ├── diffusion.rs
│   │   ├── engine.rs
│   │   ├── lib.rs
│   │   ├── main.rs
│   │   ├── metadata.rs
│   │   ├── validator.rs
│   │   └── wmse.rs
│   ├── tests/
│   │   ├── data/
│   │   │   └── grammar_golden.json
│   │   ├── parity/
│   │   │   └── make_fixtures.py
│   │   ├── engine.rs
│   │   ├── grammar.rs
│   │   └── parity.rs
│   ├── Cargo.lock
│   ├── Cargo.toml
│   ├── README.md
│   └── README_zh.md
├── scripts/
│   ├── build_reading_pages.py
│   ├── check_docs_a11y.py
│   ├── demo_h2_experience.py
│   ├── download_task_ckpt.py
│   └── export_onnx.py
├── src/
│   └── egmof/
│       ├── builder/
│       │   ├── examples/
│       │   │   ├── cifs/
│       │   │   │   ├── ecf+N331+Custom_E30.cif
│       │   │   │   ├── ecf+N331+Custom_E30.res
│       │   │   │   ├── ecf+N331+Custom_E30.sa
│       │   │   │   ├── ecf+N331+Custom_E30.vol
│       │   │   │   ├── msw+N179+E138.cif
│       │   │   │   ├── msw+N179+E138.res
│       │   │   │   ├── msw+N179+E138.sa
│       │   │   │   ├── msw+N179+E138.vol
│       │   │   │   ├── rac+N492+E11.cif
│       │   │   │   ├── rac+N492+E11.res
│       │   │   │   ├── rac+N492+E11.sa
│       │   │   │   ├── rac+N492+E11.vol
│       │   │   │   ├── sol+N343+E73.cif
│       │   │   │   ├── sol+N343+E73.res
│       │   │   │   ├── sol+N343+E73.sa
│       │   │   │   ├── sol+N343+E73.vol
│       │   │   │   ├── srs+N298+E0.cif
│       │   │   │   ├── srs+N298+E0.res
│       │   │   │   ├── srs+N298+E0.sa
│       │   │   │   ├── srs+N298+E0.vol
│       │   │   │   ├── tsx+N595+Custom_N18+E19.cif
│       │   │   │   ├── tsx+N595+Custom_N18+E19.res
│       │   │   │   ├── tsx+N595+Custom_N18+E19.sa
│       │   │   │   ├── tsx+N595+Custom_N18+E19.vol
│       │   │   │   ├── unj+N371+E217.cif
│       │   │   │   ├── unj+N371+E217.res
│       │   │   │   ├── unj+N371+E217.sa
│       │   │   │   ├── unj+N371+E217.vol
│       │   │   │   ├── zfz+N254+E84.cif
│       │   │   │   ├── zfz+N254+E84.res
│       │   │   │   ├── zfz+N254+E84.sa
│       │   │   │   └── zfz+N254+E84.vol
│       │   │   ├── examples_bb/
│       │   │   │   ├── Custom_E1.png
│       │   │   │   ├── Custom_E1.xyz
│       │   │   │   └── xtbopt.xyz
│       │   │   ├── SELFIES4CustomBB.csv
│       │   │   └── generated_cif_list.txt
│       │   ├── new_bbs/
│       │   │   ├── Gen_E1.xyz
│       │   │   ├── Gen_E10.xyz
│       │   │   ├── Gen_E11.xyz
│       │   │   ├── Gen_E12.xyz
│       │   │   ├── Gen_E13.xyz
│       │   │   ├── Gen_E14.xyz
│       │   │   ├── Gen_E15.xyz
│       │   │   ├── Gen_E16.xyz
│       │   │   ├── Gen_E17.xyz
│       │   │   ├── Gen_E18.xyz
│       │   │   ├── Gen_E19.xyz
│       │   │   ├── Gen_E2.xyz
│       │   │   ├── Gen_E20.xyz
│       │   │   ├── Gen_E21.xyz
│       │   │   ├── Gen_E22.xyz
│       │   │   ├── Gen_E23.xyz
│       │   │   ├── Gen_E24.xyz
│       │   │   ├── Gen_E25.xyz
│       │   │   ├── Gen_E26.xyz
│       │   │   ├── Gen_E27.xyz
│       │   │   ├── Gen_E28.xyz
│       │   │   ├── Gen_E29.xyz
│       │   │   ├── Gen_E3.xyz
│       │   │   ├── Gen_E30.xyz
│       │   │   ├── Gen_E31.xyz
│       │   │   ├── Gen_E32.xyz
│       │   │   ├── Gen_E33.xyz
│       │   │   ├── Gen_E34.xyz
│       │   │   ├── Gen_E35.xyz
│       │   │   ├── Gen_E36.xyz
│       │   │   ├── Gen_E37.xyz
│       │   │   ├── Gen_E38.xyz
│       │   │   ├── Gen_E39.xyz
│       │   │   ├── Gen_E4.xyz
│       │   │   ├── Gen_E40.xyz
│       │   │   ├── Gen_E41.xyz
│       │   │   ├── Gen_E42.xyz
│       │   │   ├── Gen_E43.xyz
│       │   │   ├── Gen_E44.xyz
│       │   │   ├── Gen_E45.xyz
│       │   │   ├── Gen_E46.xyz
│       │   │   ├── Gen_E47.xyz
│       │   │   ├── Gen_E48.xyz
│       │   │   ├── Gen_E49.xyz
│       │   │   ├── Gen_E5.xyz
│       │   │   ├── Gen_E50.xyz
│       │   │   ├── Gen_E51.xyz
│       │   │   ├── Gen_E52.xyz
│       │   │   ├── Gen_E6.xyz
│       │   │   ├── Gen_E7.xyz
│       │   │   ├── Gen_E8.xyz
│       │   │   ├── Gen_E9.xyz
│       │   │   ├── Gen_N1.xyz
│       │   │   ├── Gen_N10.xyz
│       │   │   ├── Gen_N11.xyz
│       │   │   ├── Gen_N12.xyz
│       │   │   ├── Gen_N13.xyz
│       │   │   ├── Gen_N14.xyz
│       │   │   ├── Gen_N15.xyz
│       │   │   ├── Gen_N16.xyz
│       │   │   ├── Gen_N17.xyz
│       │   │   ├── Gen_N18.xyz
│       │   │   ├── Gen_N19.xyz
│       │   │   ├── Gen_N2.xyz
│       │   │   ├── Gen_N20.xyz
│       │   │   ├── Gen_N21.xyz
│       │   │   ├── Gen_N22.xyz
│       │   │   ├── Gen_N23.xyz
│       │   │   ├── Gen_N24.xyz
│       │   │   ├── Gen_N25.xyz
│       │   │   ├── Gen_N26.xyz
│       │   │   ├── Gen_N27.xyz
│       │   │   ├── Gen_N3.xyz
│       │   │   ├── Gen_N4.xyz
│       │   │   ├── Gen_N5.xyz
│       │   │   ├── Gen_N6.xyz
│       │   │   ├── Gen_N7.xyz
│       │   │   ├── Gen_N8.xyz
│       │   │   └── Gen_N9.xyz
│       │   ├── README.md
│       │   ├── __init__.py
│       │   ├── build_MOFs.py
│       │   ├── make_bbs.py
│       │   └── selfies2bb.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── datamodule.py
│       │   ├── dataset.py
│       │   └── descriptor_name.json
│       ├── desc2mof/
│       │   ├── data/
│       │   │   ├── bb2selfies.pkl
│       │   │   ├── bb_cn_dict.pkl
│       │   │   ├── cn.txt
│       │   │   ├── feature_name.txt
│       │   │   ├── mean_all.csv
│       │   │   ├── metal_edge.txt
│       │   │   ├── metal_node.txt
│       │   │   ├── mof_topo_cn_dict.pkl
│       │   │   ├── selfies.txt
│       │   │   ├── selfies2bb.pkl
│       │   │   ├── std_all.csv
│       │   │   ├── topo_node_edge_name_dict.pkl
│       │   │   └── topology.txt
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── model.py
│       │   ├── predict.py
│       │   ├── preprocessing.py
│       │   ├── pretrain.py
│       │   └── utils.py
│       ├── descriptors/
│       │   ├── cif_opt/
│       │   │   ├── ecf+N331+Custom_E30.cif
│       │   │   ├── ecf+N331+Custom_E30.res
│       │   │   ├── ecf+N331+Custom_E30.sa
│       │   │   ├── ecf+N331+Custom_E30.vol
│       │   │   ├── msw+N179+E138.cif
│       │   │   ├── msw+N179+E138.res
│       │   │   ├── msw+N179+E138.sa
│       │   │   ├── msw+N179+E138.vol
│       │   │   ├── rac+N492+E11.cif
│       │   │   ├── rac+N492+E11.res
│       │   │   ├── rac+N492+E11.sa
│       │   │   ├── rac+N492+E11.vol
│       │   │   ├── sol+N343+E73.cif
│       │   │   ├── sol+N343+E73.res
│       │   │   ├── sol+N343+E73.sa
│       │   │   ├── sol+N343+E73.vol
│       │   │   ├── srs+N298+E0.cif
│       │   │   ├── srs+N298+E0.res
│       │   │   ├── srs+N298+E0.sa
│       │   │   ├── srs+N298+E0.vol
│       │   │   ├── tsx+N595+Custom_N18+E19.cif
│       │   │   ├── tsx+N595+Custom_N18+E19.res
│       │   │   ├── tsx+N595+Custom_N18+E19.sa
│       │   │   ├── tsx+N595+Custom_N18+E19.vol
│       │   │   ├── unj+N371+E217.cif
│       │   │   ├── unj+N371+E217.res
│       │   │   ├── unj+N371+E217.sa
│       │   │   ├── unj+N371+E217.vol
│       │   │   ├── zfz+N254+E84.cif
│       │   │   ├── zfz+N254+E84.res
│       │   │   ├── zfz+N254+E84.sa
│       │   │   └── zfz+N254+E84.vol
│       │   ├── examples/
│       │   │   └── descriptors.csv
│       │   ├── README.md
│       │   ├── get_all_descriptors.py
│       │   └── zeo_output.py
│       ├── mof2desc/
│       │   ├── model/
│       │   │   ├── __init__.py
│       │   │   ├── dataset.py
│       │   │   └── model.py
│       │   └── __init__.py
│       ├── prop2desc/
│       │   ├── __init__.py
│       │   ├── model.py
│       │   ├── scheduler.py
│       │   ├── train.py
│       │   ├── unet.py
│       │   └── utils.py
│       ├── __init__.py
│       ├── cli.py
│       ├── constants.py
│       ├── egmof.py
│       ├── evaluate.py
│       ├── generate.py
│       ├── train.py
│       └── utils.py
├── tests/
│   ├── conftest.py
│   ├── test_checkpoint_downloader.py
│   ├── test_config_portability.py
│   ├── test_desc2mof_utils.py
│   ├── test_diffusion_math.py
│   ├── test_generate_utils.py
│   ├── test_grammar.py
│   ├── test_prop2desc.py
│   ├── test_research_features.py
│   ├── test_selection.py
│   └── test_zeo_output.py
├── .gitignore
├── .python-version
├── AGENTS.md
├── CLAUDE.md
├── LICENSE
├── README.md
├── README_en.md
├── main.py
├── pyproject.toml
├── requirements_clean.txt
├── requirements_current.txt
└── uv.lock
```
