# Multi-Task Deep Learning for Ordinal Wagner Severity Grading and Pathology Classification of Diabetic Foot Ulcers

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbones](https://img.shields.io/badge/Backbones-EfficientNetV2--S%20%2B%20BEiT%20%2B%20DA3-003366)](docs/ARCHITECTURE.md)
[![Loss](https://img.shields.io/badge/Loss-Custom%20Ordinal%20Loss-D97706)](docs/ABLATION_SUMMARY.md)
[![Seeds](https://img.shields.io/badge/Evaluation-3--Seed%20Ablation%20(42%2C%20123%2C%202026)-2E8B57)](results/FINAL_THREE_SEED_REPORT.md)
[![Clinical Guidelines](https://img.shields.io/badge/CDS-IWGDF%202023%20%7C%20ADA%202026%20%7C%20NICE%20NG19-4B0082)](docs/EXPLAINABILITY_AND_CLINICAL_RULES.md)

**Authors:** Priyanka Saxena, Gannamaneni Venkat Rao, Nakerakanti Vignesh, Sreeharsha Mancholla, Sudeeptha Maryala, Yaragani Varshith

> **Repository Scope:** This repository presents the **reference model architecture, clinical decision-support rule engine, and verified 3-seed benchmark results** for our DFU multitask project. Full training pipelines, custom ordinal loss formulations, Jupyter notebooks, pretrained weights, and DFUC2021 raw images are kept private due to data licensing and ongoing manuscript review.

---

## 1. Problem & Clinical Motivation

Diabetic foot ulcers (DFUs) are among the most serious complications of diabetes mellitus, frequently leading to deep tissue infection, peripheral arterial ischaemia, and non-traumatic lower-limb amputation. Existing automated systems typically evaluate **pathology** (infection vs. ischaemia) and **anatomical severity** (Meggitt–Wagner grade) separately, and standard cross-entropy loss ignores the ordered clinical progression across severity grades.

This project addresses both tasks in a **single multimodal, multi-task network** trained with a **custom ordinal-aware Wagner severity objective**:
- **Task 1 — Pathology Classification (4 classes):** `None`, `Infection`, `Ischaemia`, `Both`
- **Task 2 — Ordinal Wagner Severity Grading (5 grades):** `Grade 0` (Pre-ulcerative / Intact) → `Grade 4` (Localized Gangrene)
- **Interpretability & Clinical Decision Support:** Dual-Head **Grad-CAM**, target-specific **SHAP** RGB channel attributions, and an **8-rule deterministic CDS engine** grounded in international diabetic foot guidelines.

---

## 2. Repository Structure

```text
DFU_Wagner_GitHub_Showcase/
├── README.md                                  # Project overview & headline results
├── requirements.txt                           # Core PyTorch / timm / SHAP dependencies
├── model/                                     # Reference PyTorch architecture & CDS rules
│   ├── __init__.py
│   ├── dfu_multitask_model.py                 # EfficientNetV2-S + BEiT + DA3 + SSMM + Fusion Heads
│   └── clinical_rules.py                      # 8-rule IWGDF/ADA/NICE clinical decision engine
├── docs/                                      # Technical design & analysis documentation
│   ├── ARCHITECTURE.md                        # Multimodal dataflow, SSMM & two-stage training protocol
│   ├── ABLATION_SUMMARY.md                    # 4 ablation group comparisons & high-level objective summary
│   └── EXPLAINABILITY_AND_CLINICAL_RULES.md   # Grad-CAM, SHAP & clinical rule matrix
├── results/                                   # Verified evaluation reports & aggregate tables
│   ├── FINAL_THREE_SEED_REPORT.md             # Full 3-seed report (seeds 42, 123, 2026)
│   ├── FINAL_ABLATION_REPORT.md               # Seed-42 detailed computational & ablation report
│   ├── three_seed_master_results.csv          # Aggregate test metrics CSV
│   └── cohort_summary.json                    # Verified 3,007-image split & leakage check
└── figures/                                   # Key visualization & ablation charts
    ├── multimodal_representation_overview.png
    ├── morphology_attention_maps.png
    ├── training_curves.png
    ├── three_seed_ablation_overview.png
    ├── modality_ablation_comparison.png
    ├── morphology_ablation_comparison.png
    └── gradcam_dual_head_sample.png
```

---

## 3. Architecture Summary

```mermaid
flowchart LR
    A["DFU Wound Photograph"] --> B["EfficientNetV2-S<br/>(384×384 → 1,280-d)"]
    A --> C["BEiT-Base ViT<br/>(224×224 → 768-d)"]
    A --> D["Depth Anything 3 + Depth Encoder<br/>(384×384 → 256-d)"]
    B --> E["Soft Spatial Morphology Module<br/>(12×12 Attention Gate → 512-d)"]
    D --> E
    B & C & D & E --> F["Shared Fusion Bottleneck<br/>(2,816 → 1,024-d)"]
    F --> G["Pathology Head (4 Classes)"]
    F --> H["Wagner Head (5 Grades)"]
    H -. "Trained with" .-> I["Custom Ordinal Loss<br/>(Formulation Private)"]
```

| Module | Design | Feature Dim | Reference |
|---|---|---:|---|
| Primary RGB CNN | `EfficientNetV2-S` (`384×384`) | `1,280` | [`model/dfu_multitask_model.py`](model/dfu_multitask_model.py) |
| Global Transformer | `BEiT-Base` (`224×224`) | `768` | [`model/dfu_multitask_model.py`](model/dfu_multitask_model.py) |
| Depth Stream | `DA3-Small` + 4-stage `DepthFeatureEncoder` (`384×384`) | `256` | [`model/dfu_multitask_model.py`](model/dfu_multitask_model.py) |
| Spatial Morphology | `SoftSpatialMorphologyModule` (residual 2D gate $M_{\text{attn}}$) | `512` | [`model/dfu_multitask_model.py`](model/dfu_multitask_model.py) |
| Fusion Bottleneck | `MultimodalFusionModule` (`LayerNorm` + 2-layer `GELU` MLP) | `2,816 → 1,024` | [`model/dfu_multitask_model.py`](model/dfu_multitask_model.py) |
| Ordinal Loss | **Custom Ordinal-Aware Wagner Loss** *(models ordered grade progression; exact formula withheld)* | — | [`docs/ABLATION_SUMMARY.md`](docs/ABLATION_SUMMARY.md) |
| Clinical Rules | `ClinicalRuleEngine` (8 prioritized rules, `0.55` threshold) | — | [`model/clinical_rules.py`](model/clinical_rules.py) |

### Role of the Custom Ordinal Loss
Because Meggitt–Wagner severity grades (`Grade 0` to `Grade 4`) represent an ordered clinical progression of tissue depth rather than independent categories, the Wagner grading head is trained with a **custom ordinal loss** alongside class-weighted pathology cross-entropy. This ordinal formulation accounts for severity ordering and penalizes large grade displacements more strongly than single-grade transitions, directly contributing to the gains in Wagner balanced accuracy (`93.20%`) and low MAE (`0.079–0.089`) observed in our three-seed ablations *(mathematical formulation withheld pending publication)*.

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for complete tensor shapes and two-stage GPU training details.

![Multimodal Representation Overview](figures/multimodal_representation_overview.png)

---

## 4. Curated Cohort & Evaluation Protocol

- **Cohort Size:** `3,007` clinically reviewed images selected from DFUC2021 (`5,955` total) using a Wagner confidence threshold of `≥ 0.75` ([`results/cohort_summary.json`](results/cohort_summary.json)).
- **Zero-Leakage Source-Aware Split:**
  - **Train:** `2,147` images (`2,119` patient/source groups)
  - **Validation:** `430` images (`425` source groups)
  - **Held-Out Test:** `430` images (`424` source groups)
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), PyTorch AMP (`float16`), micro-batch `8` with gradient accumulation `2`.

---

## 5. Key Three-Seed Results (`42`, `123`, `2026`)

Evaluated strictly on the **`430`-image held-out test set** across 3 independent random seeds (**Mean ± SD**). Full details in **[`docs/ABLATION_SUMMARY.md`](docs/ABLATION_SUMMARY.md)** and **[`results/FINAL_THREE_SEED_REPORT.md`](results/FINAL_THREE_SEED_REPORT.md)**.

| Study Dimension | Configuration | Pathology Bal Acc (%) | Wagner Bal Acc (%) | Wagner Macro F1 | Wagner MAE | Off-by-1 Acc (%) | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline CNN** | `A1` CNN-only (EfficientNetV2-S) | 76.18 ± 1.72 | 91.29 ± 0.51 | 0.8945 ± 0.0108 | 0.112 ± 0.014 | 96.90 ± 0.94 | 31.74 ± 1.28 |
| **CNN + ViT** | `A2` CNN + BEiT-Base | 78.33 ± 4.54 | 90.09 ± 2.62 | 0.9098 ± 0.0158 | 0.116 ± 0.028 | 96.67 ± 1.40 | 44.62 ± 2.10 |
| **No Morphology** | `B1` EffNet + BEiT + DA3 | **79.28 ± 0.84** | 90.72 ± 2.15 | 0.8925 ± 0.0315 | 0.113 ± 0.025 | 97.29 ± 1.10 | 45.22 ± 1.90 |
| **Single-Task Path** | `C1` Pathology-only | 76.73 ± 2.12 | — | — | — | — | 44.92 ± 0.93 |
| **Single-Task Wag** | `C2` Wagner-only | — | 91.19 ± 0.24 | 0.8957 ± 0.0084 | 0.117 ± 0.007 | 97.13 ± 0.36 | 45.99 ± 4.00 |
| **Full Multimodal** | `A4/B2/C3/D4` Full + Combined Ordinal | 77.94 ± 1.63 | 91.17 ± 2.18 | 0.9040 ± 0.0242 | 0.091 ± 0.008 | 97.83 ± 0.36 | 45.77 ± 1.47 |
| **Ordinal Variant A** | `D2` Ordinal Distribution (EMD) Variant | 77.99 ± 0.89 | 92.89 ± 0.84 | **0.9251 ± 0.0105** | **0.079 ± 0.008** | **98.29 ± 0.88** | 46.75 ± 0.64 |
| **Ordinal Variant B** | `D3` Ordinal Neighbor-Aware Variant | 78.00 ± 5.82 | **93.20 ± 0.69** | 0.9109 ± 0.0321 | 0.089 ± 0.016 | 97.83 ± 0.27 | 44.75 ± 0.96 |

![Three-Seed Master Ablation Overview](figures/three_seed_ablation_overview.png)

---

## 6. Explainability & Clinical Decision Support

- **Dual-Head Grad-CAM:** Highlights task-specific discriminative regions on `effnet.blocks[-1]` separately for pathology and Wagner predictions.
- **Target-Specific SHAP:** Computes RGB channel magnitude and signed pixel attributions via `shap.GradientExplainer`.
- **Guideline-Based CDS:** Translates calibrated predictions into 8 prioritized clinical actions (including automatic uncertainty abstention below `0.55` confidence). See **[`docs/EXPLAINABILITY_AND_CLINICAL_RULES.md`](docs/EXPLAINABILITY_AND_CLINICAL_RULES.md)**.

![Dual-Head Grad-CAM Sample Output](figures/gradcam_dual_head_sample.png)

---

## 7. Quick Architecture Verification

You can instantiate and verify the reference forward pass and clinical rule engine locally:

```python
import torch
from model import DFUFinalMultitaskModel, ClinicalRuleEngine

model = DFUFinalMultitaskModel(pretrained=False)
rgb_384 = torch.randn(2, 3, 384, 384)
rgb_224 = torch.randn(2, 3, 224, 224)
depth_384 = torch.rand(2, 1, 384, 384)

path_logits, wag_logits, attn_map, z_fused = model(rgb_384, rgb_224, depth_384)
print(path_logits.shape, wag_logits.shape, attn_map.shape, z_fused.shape)
# torch.Size([2, 4]) torch.Size([2, 5]) torch.Size([2, 1, 12, 12]) torch.Size([2, 1024])
```

---

## Disclaimer

This work is an academic research and clinical decision-support prototype evaluated on an internal source-partitioned cohort. Multi-center external prospective clinical validation is required before autonomous clinical deployment.

https://dfu-multitask.proudmeadow-9efdb9fd.centralindia.azurecontainerapps.io/

