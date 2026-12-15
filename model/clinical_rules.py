"""
Deterministic Clinical Decision Support (CDS) Rule Engine
Evaluates 8 priority-ordered rules over predicted DFU pathology, Wagner severity grade,
and calibrated softmax confidence thresholds (default 0.55) grounded in:
- IWGDF/IDSA Guidelines (2023)
- IWGDF PAD & Prevention Guidelines (2023)
- ADA Standards of Care (2026)
- NICE Guideline NG19
"""

PATHOLOGY_CLASSES = ["None", "Infection", "Ischaemia", "Both"]
WAGNER_GRADES = [0, 1, 2, 3, 4]


class ClinicalRuleEngine:
    """Priority-ordered deterministic rule engine for DFU clinical decision support."""

    def __init__(self, path_thresh=0.55, wag_thresh=0.55):
        self.path_thresh = path_thresh
        self.wag_thresh = wag_thresh

    def evaluate(self, pred_pathology: str, path_conf: float, pred_wagner: int, wag_conf: float) -> dict:
        # Priority 1: Model Prediction Uncertainty Abstention
        if path_conf < self.path_thresh or wag_conf < self.wag_thresh:
            return {
                "rule_name": "RULE_UNCERTAINTY_ABSTENTION",
                "priority": 1,
                "is_uncertain": True,
                "recommendation": "CLINICAL REVIEW REQUIRED — MODEL UNCERTAIN",
                "rationale_assessment": [
                    "Model prediction confidence is below the validated safety threshold for automated triage.",
                    "Image-based AI cannot replace hands-on palpation, vascular evaluation, and physical probe testing.",
                    "Perform full in-person bedside assessment to stage tissue perfusion and infection severity.",
                    "Repeat photographic documentation under orthogonal lighting if necessary.",
                ],
                "guideline_basis": "IWGDF (2023) / ADA (2026) Standards of Care — Clinical Governance & Diagnostic Principles",
            }

        # Priority 2: Critical Gangrene / Localized Tissue Necrosis
        if pred_wagner == 4:
            return {
                "rule_name": "RULE_CRITICAL_GANGRENE",
                "priority": 2,
                "is_uncertain": False,
                "recommendation": "EMERGENCY SURGICAL & VASCULAR REFERRAL REQUIRED",
                "rationale_assessment": [
                    "Visual features indicate severe localized tissue necrosis / gangrene.",
                    "Immediate bedside vascular check: pedal pulses (DP/PT), capillary refill, temperature.",
                    "Urgent Multidisciplinary Foot Team consultation for perfusion evaluation and revascularization.",
                    "Plain foot radiographs (two views) to assess for osteomyelitis or soft-tissue gas.",
                    "Empiric broad-spectrum systemic antimicrobial therapy if secondary infection is present.",
                ],
                "guideline_basis": "IWGDF (2023) PAD Guidelines (Rec 18) & IWGDF/IDSA (2023) Infection Guidelines (Rec 14)",
            }

        # Priority 3: Combined Ischaemia + Infection ('Both')
        if pred_pathology == "Both":
            return {
                "rule_name": "RULE_NEUROISCHAEMIC_INFECTED",
                "priority": 3,
                "is_uncertain": False,
                "recommendation": "URGENT MULTIDISCIPLINARY REFERRAL — NEUROISCHAEMIC INFECTED ULCER",
                "rationale_assessment": [
                    "Concomitant peripheral arterial disease and infection carries high limb-loss risk.",
                    "Perform non-invasive vascular hemodynamics (ABI / TBI) alongside infection staging.",
                    "Tissue perfusion must be evaluated in parallel with infection control.",
                    "Obtain deep tissue/bone specimen for microbiological culture prior to empiric antibiotics.",
                    "Strict non-weight-bearing pressure offloading is mandatory.",
                ],
                "guideline_basis": "IWGDF (2023) PAD Guidelines (Rec 14) & IWGDF/IDSA (2023) Infection Guidelines",
            }

        # Priority 4: Isolated Ischaemia / Suspected PAD
        if pred_pathology == "Ischaemia":
            return {
                "rule_name": "RULE_ISCHAEMIA_PAD",
                "priority": 4,
                "is_uncertain": False,
                "recommendation": "VASCULAR ASSESSMENT & PERFUSION EVALUATION INDICATED",
                "rationale_assessment": [
                    "Visual features suggest impaired microvascular or macrovascular tissue perfusion.",
                    "Measure Ankle-Brachial Index (ABI) and Toe-Brachial Index (TBI) / toe systolic pressure.",
                    "Ankle pressure < 50 mmHg or ABI < 0.4 warrants urgent vascular imaging.",
                    "Avoid aggressive sharp debridement of dry non-infected eschar until perfusion is verified.",
                    "Protect with non-constrictive dressings and optimize cardiovascular risk management.",
                ],
                "guideline_basis": "IWGDF (2023) Guidelines on the Prevention and Management of PAD in Diabetes",
            }

        # Priority 5: Deep Tissue / Osteitis (Wagner Grade 3)
        if pred_wagner == 3:
            return {
                "rule_name": "RULE_DEEP_ULCER_OSTEITIS",
                "priority": 5,
                "is_uncertain": False,
                "recommendation": "URGENT ASSESSMENT FOR DEEP ABSCESS OR OSTEOMYELITIS",
                "rationale_assessment": [
                    "Characteristics suggest deep ulceration with potential tendon, joint capsule, or bone involvement.",
                    "Perform Probe-to-Bone (PTB) test: positive gritty contact strongly indicates osteomyelitis.",
                    "Order baseline plain foot radiographs to evaluate cortical erosion or osteolysis.",
                    "Palpate for deep space fluctuance; urgent surgical drainage if compartment infection suspected.",
                    "Obtain deep wound tissue curettage for targeted microbiology.",
                ],
                "guideline_basis": "IWGDF/IDSA (2023) Guidelines on Foot Infection (Rec 36-40) & NICE NG19",
            }

        # Priority 6: Superficial or Moderate Infection
        if pred_pathology == "Infection":
            return {
                "rule_name": "RULE_SUPERFICIAL_INFECTION",
                "priority": 6,
                "is_uncertain": False,
                "recommendation": "CLINICAL INFECTION STAGING & ANTIMICROBIAL ASSESSMENT",
                "rationale_assessment": [
                    "Visual indicators suggest local inflammation (periwound erythema, warmth, exudate).",
                    "Stage infection severity per IWGDF/IDSA: Mild (<= 2 cm erythema) vs Moderate (> 2 cm, deep fascia).",
                    "Cleanse and debride non-viable tissue; do not prescribe antibiotics for uninfected wounds.",
                    "If mild infection confirmed, prescribe targeted narrow-spectrum oral antibiotics.",
                    "Implement offloading device and reassess in clinic within 48 to 72 hours.",
                ],
                "guideline_basis": "IWGDF/IDSA (2023) Guidelines on Foot Infection in Persons with Diabetes",
            }

        # Priority 7: Non-Infected Active Ulceration (Wagner Grade 1 or 2)
        if pred_pathology == "None" and pred_wagner in [1, 2]:
            return {
                "rule_name": "RULE_NON_INFECTED_ULCER",
                "priority": 7,
                "is_uncertain": False,
                "recommendation": "STANDARD SPECIALIST WOUND CARE & OFFLOADING PROTOCOL",
                "rationale_assessment": [
                    "Active full-thickness skin breakdown without overt signs of infection or ischaemia.",
                    "First-line standard of care: initiate non-removable knee-high offloading (TCC / walker).",
                    "Perform sharp debridement of surrounding hyperkeratotic callus and devitalized tissue.",
                    "Apply moisture-retentive non-adherent dressing suited to exudate level.",
                    "Inspect contralateral foot and review weekly until closed.",
                ],
                "guideline_basis": "IWGDF (2023) Practical Guidelines (Offloading & Wound Healing) & ADA (2026)",
            }

        # Priority 8: Intact At-Risk Skin (Wagner Grade 0)
        return {
            "rule_name": "RULE_PRE_ULCERATIVE_RISK",
            "priority": 8,
            "is_uncertain": False,
            "recommendation": "PREVENTATIVE FOOT SURVEILLANCE & RISK STRATIFICATION",
            "rationale_assessment": [
                "Intact skin without active full-thickness ulceration; high vigilance for pre-ulcerative breakdown.",
                "Examine foot for prominent metatarsal heads, hammer toes, callus, or fungal nail infections.",
                "Screen for loss of protective sensation with 10g Semmes-Weinstein monofilament.",
                "Prescribe appropriately fitted therapeutic footwear or custom orthoses.",
                "Provide structured patient education for daily self-inspection.",
            ],
            "guideline_basis": "IWGDF (2023) Guidelines on Prevention of Foot Ulcers & ADA (2026) Standards of Care",
        }
