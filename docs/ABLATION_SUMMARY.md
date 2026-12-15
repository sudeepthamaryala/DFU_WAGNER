# Multi-Seed Ablation Summary & Ordinal Objective Overview

## 1. Multi-Task Ordinal Learning Objective (Conceptual Overview)

Unlike standard classification models that treat disease grades as independent nominal classes, this framework uses a **custom ordinal-aware multi-task training objective** that jointly optimizes:
- **Pathology Classification:** Class-weighted objective over `None`, `Infection`, `Ischaemia`, and `Both`.
- **Ordinal Wagner Grading:** Incorporates ordinal-aware constraints (cumulative distribution alignment and neighbor-grade regularization) to penalize clinically distant grade errors and reflect the ordered progression of tissue severity (`Grade 0` → `Grade 4`).

> *Exact mathematical formulations, loss weighting coefficients, and implementation details are withheld from this public showcase prior to publication.*

---

## 2. Three-Seed Ablation Breakdown (`42`, `123`, `2026`)

All metrics below are evaluated on the fixed **430-image held-out test set** across three independent training runs (`Mean ± SD`). See [`results/FINAL_THREE_SEED_REPORT.md`](../results/FINAL_THREE_SEED_REPORT.md) and [`results/FINAL_ABLATION_REPORT.md`](../results/FINAL_ABLATION_REPORT.md) for full tables.

### A. Modality Contribution
| Configuration | Pathology Bal Acc (%) | Wagner Bal Acc (%) | Wagner MAE | Off-by-1 Acc (%) | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `A1` CNN-only (EfficientNetV2-S) | 76.18 ± 1.72 | **91.29 ± 0.51** | 0.112 ± 0.014 | 96.90 ± 0.94 | **31.74 ± 1.28** |
| `A2` CNN + BEiT-Base | **78.33 ± 4.54** | 90.09 ± 2.62 | 0.116 ± 0.028 | 96.67 ± 1.40 | 44.62 ± 2.10 |
| `A3` CNN + DA3 Depth | 75.62 ± 0.42 | 89.88 ± 1.78 | 0.119 ± 0.015 | 97.13 ± 0.75 | 34.54 ± 2.32 |
| `A4` Full Multimodal | 77.94 ± 1.63 | 91.17 ± 2.18 | **0.091 ± 0.008** | **97.83 ± 0.36** | 45.77 ± 1.47 |

![Modality Ablation Comparison](../figures/modality_ablation_comparison.png)

### B. Soft Spatial Morphology Module (SSMM)
| Configuration | Pathology Bal Acc (%) | Wagner Bal Acc (%) | Wagner MAE | Off-by-2 Err (%) |
|---|---:|---:|---:|---:|
| `B1` Without SSMM | **79.28 ± 0.84** | 90.72 ± 2.15 | 0.113 ± 0.025 | 2.71 ± 1.10 |
| `B2` With SSMM (= `A4`) | 77.94 ± 1.63 | **91.17 ± 2.18** | **0.091 ± 0.008** | **2.17 ± 0.36** |

![Morphology Ablation Comparison](../figures/morphology_ablation_comparison.png)

### C. Single-Task vs. Joint Multitask Learning
| Configuration | Pathology Bal Acc (%) | Pathology Macro F1 | Wagner Bal Acc (%) | Wagner Macro F1 | Wagner MAE |
|---|---:|---:|---:|---:|---:|
| `C1` Pathology-only | 76.73 ± 2.12 | 0.7438 ± 0.0167 | — | — | — |
| `C2` Wagner-only | — | — | **91.19 ± 0.24** | 0.8957 ± 0.0084 | 0.117 ± 0.007 |
| `C3` Joint Multitask (= `A4`) | **77.94 ± 1.63** | **0.7589 ± 0.0138** | 91.17 ± 2.18 | **0.9040 ± 0.0242** | **0.091 ± 0.008** |

### D. Ordinal-Aware Wagner Objective Ablation
| Configuration | Wagner Bal Acc (%) | Wagner Macro F1 | Wagner MAE | Off-by-1 Acc (%) | Off-by-2 Err (%) |
|---|---:|---:|---:|---:|---:|
| `D1` Standard Cross-Entropy Baseline | 91.80 ± 1.90 | 0.9186 ± 0.0221 | 0.093 ± 0.024 | 97.83 ± 0.54 | 2.17 ± 0.54 |
| `D2` Ordinal Distribution (EMD) Variant | 92.89 ± 0.84 | **0.9251 ± 0.0105** | **0.079 ± 0.008** | **98.29 ± 0.88** | **1.71 ± 0.88** |
| `D3` Ordinal Neighbor-Aware Variant | **93.20 ± 0.69** | 0.9109 ± 0.0321 | 0.089 ± 0.016 | 97.83 ± 0.27 | 2.17 ± 0.27 |
| `D4` Combined Hybrid Ordinal Variant | 91.17 ± 2.18 | 0.9040 ± 0.0242 | 0.091 ± 0.008 | 97.83 ± 0.36 | 2.17 ± 0.36 |
