# Model Architecture Specification

The proposed framework integrates four complementary visual and geometric representation streams into a shared `1,024`-dimensional bottleneck latent space to jointly predict **4-class DFU pathology** and **5-grade Meggitt–Wagner severity**.

---

## 1. System Pipeline Diagram

```mermaid
flowchart LR
    IMG["DFU RGB Image<br/>(EXIF Corrected)"] --> R384["RGB 384×384"]
    IMG --> R224["RGB 224×224"]
    IMG --> DA3["Depth Anything 3 (DA3-Small)<br/>Normalized Relative Depth 384×384"]

    R384 --> CNN["EfficientNetV2-S<br/>Spatial (B, 1280, 12, 12)<br/>Pooled (B, 1280)"]
    R224 --> VIT["BEiT-Base<br/>Global Context (B, 768)"]
    DA3 --> DENC["DepthFeatureEncoder<br/>Spatial (B, 256, 12, 12)<br/>Pooled (B, 256)"]

    CNN --> SSMM["Soft Spatial Morphology Module<br/>M_attn ∈ [0,1]^(12×12) → (B, 512)"]
    DENC --> SSMM

    CNN --> FUSE["MultimodalFusionModule<br/>Concat (2,816) → Bottleneck MLP (1,024)"]
    VIT --> FUSE
    DENC --> FUSE
    SSMM --> FUSE

    FUSE --> PATH["Pathology Head<br/>1024 → 256 → 4"]
    FUSE --> WAG["Wagner Grading Head<br/>1024 → 256 → 5"]
```

---

## 2. Branch-by-Branch Tensor Flow

| Stage | Module (`model/dfu_multitask_model.py`) | Input Tensor(s) | Output Tensor(s) | Role |
|---|---|---|---|---|
| **CNN Stream** | `EfficientNetV2-S` (`tf_efficientnetv2_s.in21k_ft_in1k`) | `(B, 3, 384, 384)` | Spatial `(B, 1280, 12, 12)`<br/>Pooled `(B, 1280)` | Local texture, erythema, exudate, and wound boundary cues |
| **Transformer Stream** | `BEiT-Base` (`beit_base_patch16_224.in22k_ft_in22k_in1k`) | `(B, 3, 224, 224)` | Pooled `(B, 768)` | Long-range global self-attention across foot anatomy |
| **Depth Stream** | `DepthFeatureEncoder` | `(B, 1, 384, 384)` | Spatial `(B, 256, 12, 12)`<br/>Pooled `(B, 256)` | Relative monocular surface geometry & cavity curvature (from DA3-Small) |
| **Morphology Gate** | `SoftSpatialMorphologyModule` | RGB `(B, 1280, 12, 12)` + Depth `(B, 256, 12, 12)` | Morphology `(B, 512)` + Gate `M_attn` `(B, 1, 12, 12)` | Residual spatial attention modulating wound morphology |
| **Fusion Bottleneck** | `MultimodalFusionModule` | Concat `(B, 2816)` | `Z_fused` `(B, 1024)` | LayerNorm + 2-layer GELU bottleneck projection (`dropout=0.2`) |
| **Task Heads** | `pathology_head`, `wagner_head` | `Z_fused` `(B, 1024)` | Path logits `(B, 4)`<br/>Wagner logits `(B, 5)` | Joint prediction of etiology and ordinal severity |

---

## 3. Soft Spatial Morphology Module (SSMM)

Unlike segmentation models that require pixel-level ground-truth masks, SSMM learns a continuous 2D spatial attention gate $M_{\text{attn}} \in [0, 1]^{12 \times 12}$ from concatenated CNN and depth spatial maps:

1. Channel-wise concatenation: $\text{Spatial}_{1536} = [\text{Spatial}_{\text{RGB}}, \text{Spatial}_{\text{Depth}}] \in \mathbb{R}^{B \times 1536 \times 12 \times 12}$
2. Bottleneck $1 \times 1$ conv (`1536 → 128`, BatchNorm, GELU) followed by $3 \times 3$ conv (`128 → 1`) and `Sigmoid` to generate $M_{\text{attn}}$.
3. Residual modulation preserves peri-wound context while amplifying ulcer regions:
   $$F_{\text{attended}} = \text{Spatial}_{\text{RGB}} \odot (1 + M_{\text{attn}})$$
4. Global spatial average pooling followed by `Linear(1280 → 512) + LayerNorm + GELU`.

![Soft Spatial Morphology Attention Maps](../figures/morphology_attention_maps.png)

> **Note:** `M_attn` represents learned soft feature attribution, not a clinical pixel-level wound segmentation mask.

---

## 4. Training Strategy Summary

- **Dataset Cohort:** `3,007` audited DFUC2021 images (`2,147` Train / `430` Val / `430` Test; `0` source-group overlap).
- **Training Objective:** Joint multitask optimization combining class-weighted pathology cross-entropy with a **custom ordinal loss** for Wagner severity grading *(exact formulation withheld prior to publication)*.
- **Synchronized Augmentations:** Spatial horizontal flips applied identically across RGB (`384×384`, `224×224`) and DA3 depth (`384×384`), with EXIF orientation normalization and photometric jitter on RGB only.
- **Two-Stage Optimization:**
  - **Stage 1 (Warmup, 3 epochs):** Freeze `EfficientNetV2-S` and `BEiT-Base`; train depth encoder, SSMM, fusion bottleneck, and heads (`AdamW`, `lr = 1e-3`).
  - **Stage 2 (Fine-Tuning, up to 8 epochs):** Unfreeze backbones with differential learning rates (`backbone_lr = 5e-5`, `head_lr = 2e-4`, `weight_decay = 1e-4`), `ReduceLROnPlateau`, AMP `float16`, micro-batch size `8`, gradient accumulation `2` (effective batch `16`), and gradient clipping `1.0`.
