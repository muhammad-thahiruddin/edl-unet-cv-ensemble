"""Publication-ready IJIST 2-column Matplotlib styling and clean scientific labels (R2, R12)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Clean scientific display names -- internal code keys MUST NEVER appear in figures/tables (R2)
METHOD_LABELS: dict[str, str] = {
    "full_edl_main": "Full EDL (CV-Ensemble)",
    "ablation_dice_only": "EDL (Dice only)",
    "ablation_dice_digamma": "EDL (Dice + Digamma)",
    "baseline_softmax_pvtv2": "Baseline (Softmax + Dice + CE)",
    "baseline_softmax_pvtv2_ts_global": "Baseline + TS (Global)",
    "baseline_softmax_pvtv2_ts_tumor": "Baseline + TS (ROI)",
    "deep_ens_edl_pvtv2": "Full EDL (Deep Ensemble)",
    "deep_ens_softmax_pvtv2": "Baseline (Deep Ensemble)",
    "mc_dropout_pvtv2": "MC Dropout (T=20)",
    "baseline_softmax_pvtv2_tta4": "Baseline + 4-way TTA",
    "full_edl_main_tta4": "Full EDL + 4-way TTA",
    "edl_resnet34": "ResNet-34 (EDL)",
    "softmax_resnet34": "ResNet-34 (Softmax + Dice + CE)",
    "nnunetv2_2d": "2D nnU-Net v2 (CV-Ensemble)",
    "s1_edl_kl_002": "EDL (lambda_KL=0.02)",
    "s1_edl_kl_010": "EDL (lambda_KL=0.10)",
    "s1_edl_tbrats_kl_020": "TBraTS-2D (lambda_KL=0.20)",
    "s1_edl_kl_100": "EDL (lambda_KL=1.00)",
    "s1_edl_anneal_1": "EDL (No Anneal)",
    "s1_edl_anneal_25": "EDL (Anneal 25)",
    "s1_edl_devis_cup_opt": "DEviS-2D (CUP)",
}

SIGNAL_LABELS: dict[str, str] = {
    "H_total": "Predictive Entropy (H)",
    "H_expected": "Expected Entropy (H_bar)",
    "MI": "Mutual Information (MI)",
    "U_Ens": "Ensemble Variance (U_Ens)",
    "U_EDL": "Evidential Vacuity (U_EDL)",
    "one_minus_conf": "1 - Confidence",
}

# Okabe-Ito colorblind-safe palette
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#F0E442",  # yellow
]


def display_method(key: str) -> str:
    return METHOD_LABELS.get(key, key.replace("_", " ").title())


def display_signal(key: str) -> str:
    return SIGNAL_LABELS.get(key, key)


def apply_ijist_style() -> None:
    """Apply clean 2-column IJIST print styling with effective font size >= 8.5 pt."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.titlesize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )
