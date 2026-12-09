# CatLog benchmark and ablations

The reference is the ESM2-650M / CheMeleon three-seed Enz2Prop ensemble. All figures report absolute scores on CatLog. Each comparison uses identical eligible measurements for the two models. [Random-test scores](random-test.csv) · [MAEs and cohort counts](matched-mae.csv)

## Reference results

| Cohort | Km MAE (n) | kcat MAE (n) | Measured kcat/Km MAE (n) |
|---|---:|---:|---:|
| Validation | 0.452 (3,167) | 0.509 (2,571) | 0.676 (2,347) |
| Random test | 0.456 (3,502) | 0.507 (2,840) | 0.682 (2,580) |
| OOD40 | 0.711 (77) | 1.083 (54) | 1.087 (35) |
| OOD60 | 0.685 (112) | 0.935 (84) | 0.981 (60) |
| OOD80 | 0.669 (138) | 0.903 (101) | 0.947 (76) |
| OOD99 | 0.643 (161) | 0.950 (119) | 0.990 (89) |

## CatLog baseline comparisons

### Random test

![Random-test metrics for enzyme kinetics on matched rows](../figures/benchmark-test.svg)

We trained all five published baselines from scratch on the CatLog training split using each method’s official training code. The training-median and ridge regression controls use the same split. [Control scripts](../../scripts/linear_controls/) · [Control scores and sample counts](linear-controls.csv)

The table gives absolute scores and the number of measured pairs for each model. The additional Enz2Prop rows for CatPred use the same eligible measurements as CatPred. The split is fixed across all metrics. R² measures explained variation relative to predicting the test mean. Spearman ρ measures rank association. RMSE and MAE use log₁₀ units.

| Paper | Metrics shared with this comparison | Authors’ training code |
|---|---|---|
| [OmniESI, Fig. 2](https://arxiv.org/html/2506.17963v1) | R² and MAE | [OmniESI](https://github.com/Hong-yu-Zhang/OmniESI) |
| [CatPred, Table 2](https://www.nature.com/articles/s41467-025-57215-9) | R² and MAE | [CatPred](https://github.com/maranasgroup/CatPred) |
| [UniKP, Fig. 3](https://www.nature.com/articles/s41467-023-44113-1) | R² and RMSE | [UniKP](https://github.com/Luo-SynBioLab/UniKP) |
| [CataPro, Fig. 2](https://www.nature.com/articles/s41467-025-58038-4) | Spearman ρ and RMSE | [CataPro](https://github.com/zchwang/CataPro) |
| [DLKcat, Fig. 2 and Supplementary Fig. 5](https://www.nature.com/articles/s41929-022-00798-z) | RMSE during training | [DLKcat](https://github.com/SysBioChalmers/DLKcat) |

### Out-of-distribution test sets

![Absolute MAE for four nested sequence-identity cohorts](../figures/benchmark-ood-mae.svg)

Each panel shows one endpoint at four sequence-identity cutoffs. The counts below each cutoff give the number of measured targets. All methods shown in a panel share the same eligible rows at that cutoff. Each series uses its own absolute MAE.

CataPro uses ten members. UniKP uses one forest per endpoint. CatPred uses ten members per supported endpoint and DLKcat supplies a single kcat model. For CatPred and DLKcat the CSV gives the Enz2Prop score on each method’s eligible cohort. This can differ from the full-cohort score above.

## Protein and molecular encoders

![Matched encoder comparisons](../figures/encoder-mae.svg)

In both heatmaps, darker cells indicate lower MAE. Each endpoint and cohort uses one linear color scale shared across both figures, with limits set by the lowest and highest displayed scores for that column.

The first nine rows cross three protein encoders with three molecular encoders. Each model uses seeds 0, 10 and 20. The size experiments fix CheMeleon and vary the protein encoder. ESM2-3B lowered Km MAE relative to ESM2-650M on all four OOD cohorts. Its kcat and efficiency rankings varied by cohort.

## Architecture ablations

![Matched uniform-attention, tied-exchange and zero-skip comparisons](../figures/architecture-mae.svg)

All three architecture ablations use the reference protein and molecule encoders. The plotted MAEs are point estimates on each cohort. OOD cohorts overlap and the smallest efficiency cohort has 35 measurements.

## Joint and single-task training

MAE in log₁₀ units on the same labeled pairs. Each ensemble averages predictions from seeds 0, 10, and 20. The joint model selects one epoch per seed across all endpoints. Each single-task model selects its epoch using its own validation MAE. [Training configs and commands](../experiments.md#single-task-training)

| Endpoint | Training | Validation | Random test | OOD40 | OOD60 | OOD80 | OOD99 |
|---|---|---:|---:|---:|---:|---:|---:|
| Km | Joint | 0.452 | 0.456 | 0.711 | 0.685 | 0.669 | 0.643 |
| Km | Single-task | 0.445 | 0.452 | 0.690 | 0.669 | 0.649 | 0.626 |
| kcat | Joint | 0.509 | 0.507 | 1.083 | 0.935 | 0.903 | 0.950 |
| kcat | Single-task | 0.514 | 0.511 | 1.076 | 0.938 | 0.909 | 0.967 |
| Measured kcat/Km | Joint | 0.676 | 0.682 | 1.087 | 0.981 | 0.947 | 0.990 |
| Measured kcat/Km | Single-task | 0.682 | 0.690 | 1.080 | 0.970 | 0.949 | 1.002 |

## Regenerate the figures

```bash
uv run --locked --extra plots python scripts/plot_results.py
```
