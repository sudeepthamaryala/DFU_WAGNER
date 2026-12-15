# Explainability & Rule-Based Clinical Decision Support

## 1. Visual Explainability

### Dual-Head Grad-CAM
- **Target Layer:** Final convolutional block of EfficientNetV2-S (`model.effnet.blocks[-1]`), producing `12 × 12` spatial feature maps and gradients.
- **Execution:** Run separately for the predicted **Pathology** class logit and predicted **Wagner** grade logit, then bilinearly upsampled to `384 × 384` and normalized to `[0, 1]`.
- **Spatial Activation Partitioning:** Activation mass is quantified across Focal (`CAM >= 0.70`), Secondary Margin (`0.40 <= CAM < 0.70`), and Peripheral (`0.15 <= CAM < 0.40`) zones.

![Dual-Head Grad-CAM Sample](../figures/gradcam_dual_head_sample.png)

### Target-Specific SHAP Attribution
- **Explainer:** `shap.GradientExplainer` applied to the `384 × 384` RGB branch via a target-logit wrapper (holding BEiT and depth inputs fixed for the sample), using an all-zero baseline tensor (`nsamples = 5`).
- **Outputs:** Combined and per-channel (`Red`, `Green`, `Blue`) attribution maps in both magnitude and signed diverging modes, plus relative RGB channel attribution percentages.

---

## 2. Deterministic Clinical Decision Support (CDS) Rule Engine

Implemented in [`model/clinical_rules.py`](../model/clinical_rules.py), `ClinicalRuleEngine` evaluates **8 priority-ordered rules** over predicted pathology, predicted Wagner grade, and confidence scores (`threshold = 0.55`), grounded in **IWGDF/IDSA 2023**, **IWGDF 2023**, **ADA 2026**, and **NICE NG19** guidelines:

| Priority | Rule ID | Trigger Condition | Clinical Recommendation | Guideline Basis |
|---:|---|---|---|---|
| **1** | `RULE_UNCERTAINTY_ABSTENTION` | `path_conf < 0.55` OR `wag_conf < 0.55` | Clinical Review Required — Model Uncertain | IWGDF (2023) / ADA (2026) |
| **2** | `RULE_CRITICAL_GANGRENE` | `pred_wagner == 4` | Emergency Surgical & Vascular Referral Required | IWGDF (2023) PAD Rec 18 & IDSA Rec 14 |
| **3** | `RULE_NEUROISCHAEMIC_INFECTED` | `pred_pathology == "Both"` | Urgent Multidisciplinary Referral — Neuroischaemic Infected Ulcer | IWGDF (2023) PAD Rec 14 & IDSA |
| **4** | `RULE_ISCHAEMIA_PAD` | `pred_pathology == "Ischaemia"` | Vascular Assessment & Perfusion Evaluation Indicated | IWGDF (2023) PAD Guidelines |
| **5** | `RULE_DEEP_ULCER_OSTEITIS` | `pred_wagner == 3` | Urgent Assessment for Deep Abscess or Osteomyelitis | IWGDF/IDSA (2023) Rec 36–40 & NICE NG19 |
| **6** | `RULE_SUPERFICIAL_INFECTION` | `pred_pathology == "Infection"` | Clinical Infection Staging & Antimicrobial Assessment | IWGDF/IDSA (2023) Infection Guidelines |
| **7** | `RULE_NON_INFECTED_ULCER` | `pred_pathology == "None"` AND `pred_wagner in {1, 2}` | Standard Specialist Wound Care & Offloading Protocol | IWGDF (2023) Practical Guidelines & ADA (2026) |
| **8** | `RULE_PRE_ULCERATIVE_RISK` | Default (`Wagner == 0`) | Preventative Foot Surveillance & Risk Stratification | IWGDF (2023) Prevention & ADA (2026) |
