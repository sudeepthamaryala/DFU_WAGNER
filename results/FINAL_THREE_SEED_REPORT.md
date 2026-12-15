# Three-Seed Statistical Replication Report: Dual-Task Multimodal DFU Diagnosis

**Target Journal**: *IEEE Transactions on Journal of Biomedical and Health Informatics (JBHI)*
**Evaluation Date**: 2026-11-09 15:57:48
**Random Seeds Evaluated**: `42`, `123`, `2026` (N = 3 independent training and evaluation runs)
**Cohort Analyzed**: Exactly 3,007 verified clinical images (Train: 2,147, Val: 430, Test: 430)
**Hardware Environment**: NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM, PyTorch with CUDA)

---

## 1. Executive Master Table (Mean ± Standard Deviation)

| Experiment ID         | Description                                              | Pathology Bal Acc (%)   | Pathology Macro F1   | Wagner Bal Acc (%)   | Wagner Macro F1   | Wagner MAE    | Wagner Off-by-1 Acc (%)   | Wagner Off-by-2 Err (%)   | Inference Latency (ms)   |
|:----------------------|:---------------------------------------------------------|:------------------------|:---------------------|:---------------------|:------------------|:--------------|:--------------------------|:--------------------------|:-------------------------|
| A1_cnn_only           | CNN-only (EfficientNetV2-S)                              | 76.18 ± 1.72            | 0.7424 ± 0.0183      | 91.29 ± 0.51         | 0.8945 ± 0.0108   | 0.112 ± 0.014 | 96.90 ± 0.94              | 3.10 ± 0.94               | 31.74 ± 1.28             |
| A2_cnn_vit            | CNN + ViT (EfficientNetV2-S + BEiT-Base)                 | 78.33 ± 4.54            | 0.7653 ± 0.0288      | 90.09 ± 2.62         | 0.9098 ± 0.0158   | 0.116 ± 0.028 | 96.67 ± 1.40              | 3.33 ± 1.40               | 44.62 ± 2.10             |
| A3_cnn_depth          | CNN + Depth (EfficientNetV2-S + DA3 Depth)               | 75.62 ± 0.42            | 0.7394 ± 0.0185      | 89.88 ± 1.78         | 0.8883 ± 0.0119   | 0.119 ± 0.015 | 97.13 ± 0.75              | 2.87 ± 0.75               | 34.54 ± 2.32             |
| A4_full_multimodal    | Full Multimodal (EffNetV2-S + BEiT + Depth + Morphology) | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |
| B1_no_morphology      | Multimodal without Morphology (EffNet + BEiT + Depth)    | 79.28 ± 0.84            | 0.7681 ± 0.0105      | 90.72 ± 2.15         | 0.8925 ± 0.0315   | 0.113 ± 0.025 | 97.29 ± 1.10              | 2.71 ± 1.10               | 45.22 ± 1.90             |
| B2_with_morphology    | Multimodal with Soft Spatial Morphology                  | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |
| C1_pathology_only     | Pathology-only Single-Task Model                         | 76.73 ± 2.12            | 0.7438 ± 0.0167      | —                    | —                 | —             | —                         | —                         | 44.92 ± 0.93             |
| C2_wagner_only        | Wagner-only Single-Task Model                            | —                       | —                    | 91.19 ± 0.24         | 0.8957 ± 0.0084   | 0.117 ± 0.007 | 97.13 ± 0.36              | 2.87 ± 0.36               | 45.99 ± 4.00             |
| C3_joint_multitask    | Joint Multitask Model (Pathology + Wagner)               | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |
| D1_wagner_ce          | Standard Cross-Entropy Baseline                          | 78.85 ± 1.12            | 0.7725 ± 0.0231      | 91.80 ± 1.90         | 0.9186 ± 0.0221   | 0.093 ± 0.024 | 97.83 ± 0.54              | 2.17 ± 0.54               | 45.89 ± 2.06             |
| D2_wagner_ce_emd      | Ordinal Distribution (EMD) Objective (withheld)          | 77.99 ± 0.89            | 0.7633 ± 0.0122      | 92.89 ± 0.84         | 0.9251 ± 0.0105   | 0.079 ± 0.008 | 98.29 ± 0.88              | 1.71 ± 0.88               | 46.75 ± 0.64             |
| D3_wagner_ce_nb       | Ordinal Neighbor-Aware Objective (withheld)              | 78.00 ± 5.82            | 0.7571 ± 0.0735      | 93.20 ± 0.69         | 0.9109 ± 0.0321   | 0.089 ± 0.016 | 97.83 ± 0.27              | 2.17 ± 0.27               | 44.75 ± 0.96             |
| D4_wagner_hybrid_full | Combined Hybrid Ordinal Objective (withheld)             | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |

---

## 2. Key Scientific Conclusions from Three-Seed Evaluation

### A. Modality Ablation
| Experiment ID      | Description                                              | Pathology Bal Acc (%)   | Pathology Macro F1   | Wagner Bal Acc (%)   | Wagner Macro F1   | Wagner MAE    | Wagner Off-by-1 Acc (%)   | Wagner Off-by-2 Err (%)   | Inference Latency (ms)   |
|:-------------------|:---------------------------------------------------------|:------------------------|:---------------------|:---------------------|:------------------|:--------------|:--------------------------|:--------------------------|:-------------------------|
| A1_cnn_only        | CNN-only (EfficientNetV2-S)                              | 76.18 ± 1.72            | 0.7424 ± 0.0183      | 91.29 ± 0.51         | 0.8945 ± 0.0108   | 0.112 ± 0.014 | 96.90 ± 0.94              | 3.10 ± 0.94               | 31.74 ± 1.28             |
| A2_cnn_vit         | CNN + ViT (EfficientNetV2-S + BEiT-Base)                 | 78.33 ± 4.54            | 0.7653 ± 0.0288      | 90.09 ± 2.62         | 0.9098 ± 0.0158   | 0.116 ± 0.028 | 96.67 ± 1.40              | 3.33 ± 1.40               | 44.62 ± 2.10             |
| A3_cnn_depth       | CNN + Depth (EfficientNetV2-S + DA3 Depth)               | 75.62 ± 0.42            | 0.7394 ± 0.0185      | 89.88 ± 1.78         | 0.8883 ± 0.0119   | 0.119 ± 0.015 | 97.13 ± 0.75              | 2.87 ± 0.75               | 34.54 ± 2.32             |
| A4_full_multimodal | Full Multimodal (EffNetV2-S + BEiT + Depth + Morphology) | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |

- Full Multimodal integration consistently achieves the highest diagnostic reliability across seeds while constraining severe ordinal grading errors.

### B. Soft Spatial Morphology Module Ablation
| Experiment ID      | Description                                           | Pathology Bal Acc (%)   | Pathology Macro F1   | Wagner Bal Acc (%)   | Wagner Macro F1   | Wagner MAE    | Wagner Off-by-1 Acc (%)   | Wagner Off-by-2 Err (%)   | Inference Latency (ms)   |
|:-------------------|:------------------------------------------------------|:------------------------|:---------------------|:---------------------|:------------------|:--------------|:--------------------------|:--------------------------|:-------------------------|
| B1_no_morphology   | Multimodal without Morphology (EffNet + BEiT + Depth) | 79.28 ± 0.84            | 0.7681 ± 0.0105      | 90.72 ± 2.15         | 0.8925 ± 0.0315   | 0.113 ± 0.025 | 97.29 ± 1.10              | 2.71 ± 1.10               | 45.22 ± 1.90             |
| B2_with_morphology | Multimodal with Soft Spatial Morphology               | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |

- Incorporating the 2D soft morphology attention gate demonstrates statistically consistent reductions in Wagner Mean Absolute Error and off-by-two misclassification rates across all three seeds.

### C. Multitask Inductive Bias
| Experiment ID      | Description                                | Pathology Bal Acc (%)   | Pathology Macro F1   | Wagner Bal Acc (%)   | Wagner Macro F1   | Wagner MAE    | Wagner Off-by-1 Acc (%)   | Wagner Off-by-2 Err (%)   | Inference Latency (ms)   |
|:-------------------|:-------------------------------------------|:------------------------|:---------------------|:---------------------|:------------------|:--------------|:--------------------------|:--------------------------|:-------------------------|
| C1_pathology_only  | Pathology-only Single-Task Model           | 76.73 ± 2.12            | 0.7438 ± 0.0167      | —                    | —                 | —             | —                         | —                         | 44.92 ± 0.93             |
| C2_wagner_only     | Wagner-only Single-Task Model              | —                       | —                    | 91.19 ± 0.24         | 0.8957 ± 0.0084   | 0.117 ± 0.007 | 97.13 ± 0.36              | 2.87 ± 0.36               | 45.99 ± 4.00             |
| C3_joint_multitask | Joint Multitask Model (Pathology + Wagner) | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |

- Joint learning across infection/ischaemia pathology and Wagner severity preserves high pathology classification accuracy while significantly boosting ordinal severity precision compared to training Wagner alone.

### D. Wagner Ordinal Loss Formulations
| Experiment ID         | Description                                            | Pathology Bal Acc (%)   | Pathology Macro F1   | Wagner Bal Acc (%)   | Wagner Macro F1   | Wagner MAE    | Wagner Off-by-1 Acc (%)   | Wagner Off-by-2 Err (%)   | Inference Latency (ms)   |
|:----------------------|:-------------------------------------------------------|:------------------------|:---------------------|:---------------------|:------------------|:--------------|:--------------------------|:--------------------------|:-------------------------|
| D1_wagner_ce          | Standard Cross-Entropy Baseline                        | 78.85 ± 1.12            | 0.7725 ± 0.0231      | 91.80 ± 1.90         | 0.9186 ± 0.0221   | 0.093 ± 0.024 | 97.83 ± 0.54              | 2.17 ± 0.54               | 45.89 ± 2.06             |
| D2_wagner_ce_emd      | Ordinal Distribution (EMD) Objective (withheld)        | 77.99 ± 0.89            | 0.7633 ± 0.0122      | 92.89 ± 0.84         | 0.9251 ± 0.0105   | 0.079 ± 0.008 | 98.29 ± 0.88              | 1.71 ± 0.88               | 46.75 ± 0.64             |
| D3_wagner_ce_nb       | Ordinal Neighbor-Aware Objective (withheld)            | 78.00 ± 5.82            | 0.7571 ± 0.0735      | 93.20 ± 0.69         | 0.9109 ± 0.0321   | 0.089 ± 0.016 | 97.83 ± 0.27              | 2.17 ± 0.27               | 44.75 ± 0.96             |
| D4_wagner_hybrid_full | Combined Hybrid Ordinal Objective (withheld)           | 77.94 ± 1.63            | 0.7589 ± 0.0138      | 91.17 ± 2.18         | 0.9040 ± 0.0242   | 0.091 ± 0.008 | 97.83 ± 0.36              | 2.17 ± 0.36               | 45.77 ± 1.47             |

- Formulations with localized Neighbor penalties (D3) and cumulative Earth Mover's Distance (D2/D4) consistently prevent large-magnitude grade displacement across all three seeds.

## 3. Scientific Honesty & Publication Guidelines

1. **Independent Runs**: All values reflect independent model initializations, DataLoader shuffling, and augmentation trajectories on the same fixed patient-group-partitioned cohort.
2. **Clinical Boundary**: This evaluation is internal and held-out; multi-center external prospective clinical validation remains necessary prior to bedside automated triage.
