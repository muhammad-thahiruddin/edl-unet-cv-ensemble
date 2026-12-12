"""Single-source-of-truth Markdown and Wiley USG.cls / Supplementary LaTeX table generator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brain_uq.viz.style import display_method

# Canonical logical presentation order matching Table 2 in manuscript_ijist.tex
VARIANT_ORDER: list[str] = [
    "full_edl_main",
    "full_edl_main_seed2026",
    "full_edl_main_seed123",
    "deep_ens_edl_pvtv2",
    "ablation_dice_digamma",
    "ablation_dice_only",
    "full_edl_main_tta4",
    "baseline_softmax_pvtv2",
    "baseline_softmax_pvtv2_ts_global",
    "baseline_softmax_pvtv2_ts_tumor",
    "deep_ens_softmax_pvtv2",
    "baseline_softmax_pvtv2_tta4",
    "mc_dropout_pvtv2",
    "nnunetv2_2d",
    "edl_resnet34",
    "softmax_resnet34",
]

LATEX_METHOD_NAMES: dict[str, str] = {
    "full_edl_main": r"\textbf{Full EDL (5-fold CV, seed 42)}",
    "full_edl_main_seed2026": "Full EDL (5-fold CV, seed 2026)",
    "full_edl_main_seed123": r"Full EDL (5-fold CV, seed 123)$^\dagger$",
    "deep_ens_edl_pvtv2": "Full EDL (5-seed Deep Ens.)",
    "ablation_dice_digamma": "EDL (Dice + Digamma)",
    "ablation_dice_only": "EDL (Dice only)",
    "full_edl_main_tta4": "Full EDL + 4-way TTA",
    "baseline_softmax_pvtv2": "Baseline (Softmax + Dice + CE)",
    "baseline_softmax_pvtv2_ts_global": r"Baseline + TS ($T_{\mathrm{global}}$)",
    "baseline_softmax_pvtv2_ts_tumor": r"Baseline + TS ($T_{\mathrm{tumor}}$)",
    "deep_ens_softmax_pvtv2": "Baseline (5-seed Deep Ens.)",
    "baseline_softmax_pvtv2_tta4": "Baseline + 4-way TTA",
    "mc_dropout_pvtv2": r"MC Dropout ($T{=}20$)",
    "nnunetv2_2d": "2D nnU-Net v2 (ResEnc-M)",
    "edl_resnet34": "ResNet-34 (EDL)",
    "softmax_resnet34": "ResNet-34 (Softmax + Dice + CE)",
}

LATEX_SIGNAL_NAMES: dict[str, str] = {
    "H_total": r"$H$",
    "H_expected": r"$\bar{H}$",
    "MI": r"$\mathrm{MI}$",
    "U_Ens": r"$U_{\mathrm{Ens}}$",
    "U_EDL": r"$U_{\mathrm{EDL}}$",
    "one_minus_conf": r"$1{-}\bar{p}_{\max}$",
    "F_rank_dual": r"$F_{\mathrm{rank}}$",
}


def _fmt(val: Any, nd: int = 4) -> str:
    if val is None:
        return "---"
    try:
        f = float(val)
        if f != f:
            return "---"
        return f"{f:.{nd}f}"
    except Exception:
        return str(val)


def _fmt_p(val: Any) -> str:
    if val is None:
        return "---"
    try:
        f = float(val)
        if f != f:
            return "---"
        if f < 1e-4:
            exp = int(f"{f:.1e}".split("e")[1])
            mant = float(f"{f:.1e}".split("e")[0])
            return rf"${mant:.1f}\times 10^{{{exp}}}$"
        return f"{f:.4f}"
    except Exception:
        return str(val)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _usg_table(
    headers: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
    tabnote: str = "",
    col_spec: str | None = None,
    wide: bool = True,
    fontsize: str = r"\scriptsize",
    tabcolsep: str = "3.0pt",
    midrules_before: set[int] | None = None,
) -> str:
    """Format a publication table matching Wiley IJIST USG.cls (`\\tbl` + `tabnote`)."""
    env = "table*" if wide else "table"
    cspec = col_spec or ("l" + "r" * (len(headers) - 1))
    mset = midrules_before or set()
    body_lines: list[str] = []
    for idx, r in enumerate(rows):
        if idx in mset:
            body_lines.append(r"\midrule")
        body_lines.append(" & ".join(r) + r" \\")
    body = "\n".join(body_lines)
    note_block = f"\\begin{{tabnote}}\n{tabnote}\n\\end{{tabnote}}\n" if tabnote else ""
    return (
        f"\\begin{{{env}}}[t]\n"
        f"\\centering\n"
        f"\\tbl{{{caption}\\label{{{label}}}}}\n"
        f"{fontsize}\n"
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
        f"\\begin{{tabular}}{{{cspec}}}\n"
        f"\\toprule\n"
        f"{' & '.join(headers)} \\\\\n"
        f"\\midrule\n"
        f"{body}\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"{note_block}"
        f"\\end{{{env}}}\n"
    )


def _supp_table(
    headers: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
    note: str = "",
    col_spec: str | None = None,
    fontsize: str = r"\scriptsize",
    tabcolsep: str = "3.5pt",
    midrules_before: set[int] | None = None,
) -> str:
    """Format a standard `article`-class booktabs table for Supplementary Material."""
    cspec = col_spec or ("l" + "r" * (len(headers) - 1))
    mset = midrules_before or set()
    body_lines: list[str] = []
    for idx, r in enumerate(rows):
        if idx in mset:
            body_lines.append(r"\midrule")
        body_lines.append(" & ".join(r) + r" \\")
    body = "\n".join(body_lines)
    note_block = (
        f"\\par\\vspace{{3pt}}\\noindent\\parbox{{\\linewidth}}{{\\scriptsize\\textit{{Note:}} {note}}}\n"
        if note
        else ""
    )
    return (
        f"\\begin{{table}}[htbp]\n"
        f"\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{fontsize}\n"
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
        f"\\begin{{tabular}}{{{cspec}}}\n"
        f"\\toprule\n"
        f"{' & '.join(headers)} \\\\\n"
        f"\\midrule\n"
        f"{body}\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"{note_block}"
        f"\\end{{table}}\n"
    )


def _ordered_variants(variants: dict[str, Any]) -> list[str]:
    ordered = [v for v in VARIANT_ORDER if v in variants]
    for v in variants:
        if v not in ordered:
            ordered.append(v)
    return ordered


def _lmethod(vkey: str) -> str:
    return LATEX_METHOD_NAMES.get(vkey, display_method(vkey).replace("_", r"\_"))


def generate_all_tables(
    eval_dir: Path | str,
    splits_dir: Path | str,
    out_dir: Path | str,
    shifts_dir: Path | str | None = None,
) -> list[Path]:
    """Generate Markdown summary, Wiley USG.cls main LaTeX tables, and Supplementary tables."""
    edir = Path(eval_dir)
    sdir = Path(splits_dir)
    odir = Path(out_dir)
    shdir = Path(shifts_dir) if shifts_dir is not None else edir.parent / "eval_shifts"
    latex_dir = odir / "tables_latex"
    supp_dir = odir / "tables_supp"
    latex_dir.mkdir(parents=True, exist_ok=True)
    supp_dir.mkdir(parents=True, exist_ok=True)

    md_sections: list[str] = ["# Auto-Generated Paper Tables (`brain_uq` v2)\n"]
    written: list[Path] = []

    test_suite_path = edir / "test_suite_summary.json"
    if test_suite_path.exists():
        ts = json.loads(test_suite_path.read_text(encoding="utf-8"))
        variants = ts.get("variants", {})
        pw = ts.get("pairwise_comparisons", {})
        vlist = _ordered_variants(variants)

        # ------------------------------------------------------------------
        # MAIN TABLE 5: Clean-Test Segmentation & Boundary Benchmark
        # ------------------------------------------------------------------
        h_md = ["Method", "Per-Image Dice", "Median [IQR]", "Pooled Dice", "Per-Image IoU", "HD95 (px)", "ASSD (px)", "Dice < 0.50"]
        r_md: list[list[str]] = []
        r_tex: list[list[str]] = []
        best_dice = max(float(variants[v]["segmentation"]["overall"]["dice_mean"]) for v in vlist)
        best_hd95 = min(float(variants[v]["segmentation"]["overall"]["hd95_px_median"]) for v in vlist)

        for vkey in vlist:
            ov = variants[vkey]["segmentation"]["overall"]
            dm, dsd = float(ov["dice_mean"]), float(ov["dice_sd"])
            dmed, diqr = float(ov["dice_median"]), float(ov["dice_iqr"])
            pdice = float(ov["pooled_dice"])
            ioum = float(ov["iou_mean"])
            hdmed = float(ov["hd95_px_median"])
            assdmed = float(ov["assd_px_median"])
            nlt = int(ov.get("n_dice_lt_05", 0))
            plt_v = float(ov.get("pct_dice_lt_05", 0.0))
            nemp = int(ov.get("n_empty_pred", 0))

            r_md.append([
                display_method(vkey),
                f"{dm:.4f} ± {dsd:.4f}",
                f"{dmed:.4f} [{diqr:.4f}]",
                f"{pdice:.4f}",
                f"{ioum:.4f}",
                f"{hdmed:.2f} (empty={nemp})",
                f"{assdmed:.2f}",
                f"{nlt} ({plt_v:.2f}%)",
            ])
            dm_str = rf"\textbf{{{dm:.4f}}} $\pm$ {dsd:.4f}" if abs(dm - best_dice) < 1e-6 else rf"{dm:.4f} $\pm$ {dsd:.4f}"
            hd_str = rf"\textbf{{{hdmed:.2f}}}" if abs(hdmed - best_hd95) < 1e-6 else f"{hdmed:.2f}"
            if nemp > 0:
                hd_str += f" ({nemp})"
            r_tex.append([
                _lmethod(vkey),
                dm_str,
                f"{dmed:.4f} [{diqr:.4f}]",
                f"{pdice:.4f}",
                f"{ioum:.4f}",
                hd_str,
                f"{assdmed:.2f}",
                rf"{nlt} ({plt_v:.2f}\%)",
            ])

        md_sections.append("## Table 5: Main Clean-Test Segmentation & Boundary Benchmark (N = 623)\n" + _md_table(h_md, r_md) + "\n")
        # Determine divider indices between EDL family, Softmax family, and alternate paradigms/backbones
        mid_seg = {i for i, v in enumerate(vlist) if v in ("baseline_softmax_pvtv2", "mc_dropout_pvtv2", "edl_resnet34")}
        t5_note = (
            r"Primary metric is per-image Dice (mean $\pm$ SD and median [IQR]) across all $N=623$ deduplicated, cluster-disjoint test slices; "
            r"HD95 and ASSD report medians in pixels across non-empty predictions (parenthetical counts indicate empty predictions, $n_{\mathrm{empty}}$). "
            r"Formal two one-sided equivalence tests (TOST, $\Delta = \pm 0.010$ Dice) confirm statistical equivalence of Full EDL (5-fold CV) against "
            r"Baseline Softmax ($\Delta = +0.0013$, $p_{\mathrm{TOST},t} = 7.8\times 10^{-6}$), 2D nnU-Net v2 ($\Delta = -0.0022$, $p_{\mathrm{TOST},t} = 0.0148$), "
            r"and Full EDL 5-seed Deep Ensemble ($\Delta = +0.0011$, $p_{\mathrm{TOST},t} = 1.7\times 10^{-10}$), whereas PVTv2 significantly outperforms ResNet-34 EDL "
            r"($\Delta = +0.0094$, cluster-bootstrap 95\% CI $[+0.0028, +0.0163]$, $p = 0.004$; full tests in Table~S7). "
            r"$^\dagger$In seed~123, fold~3 experienced early background collapse after epoch~1 (best epoch~1, validation Dice $0.5542$, early-stopped at epoch~11); the remaining four folds sustained ensemble Dice ($0.8229$) while degrading calibration (Table~\ref{tab:calibration})."
        )
        tp5 = latex_dir / "tab_segmentation.tex"
        tp5.write_text(
            _usg_table(
                [r"\textbf{Method}", r"\textbf{Per-Image Dice}", r"\textbf{Med.\ [IQR]}", r"\textbf{Pooled Dice}", r"\textbf{Per-Image IoU}", r"\textbf{HD95 (px)}", r"\textbf{ASSD (px)}", r"\textbf{Dice $< 0.50$}"],
                r_tex,
                r"Segmentation accuracy and boundary metrics on the deduplicated cluster-disjoint BRISC clean test split ($N = 623$ tumor-bearing slices).",
                "tab:segmentation",
                tabnote=t5_note,
                col_spec="lrrrrrrr",
                fontsize=r"\scriptsize",
                tabcolsep="3.2pt",
                midrules_before=mid_seg,
            ),
            encoding="utf-8",
        )
        written.append(tp5)

        # ------------------------------------------------------------------
        # MAIN TABLE 6: Calibration (Global vs. Fixed Dilated-GT ROI)
        # ------------------------------------------------------------------
        cal_keys = [
            v for v in (
                "full_edl_main",
                "full_edl_main_seed2026",
                "full_edl_main_seed123",
                "deep_ens_edl_pvtv2",
                "ablation_dice_digamma",
                "ablation_dice_only",
                "baseline_softmax_pvtv2",
                "baseline_softmax_pvtv2_ts_global",
                "baseline_softmax_pvtv2_ts_tumor",
                "deep_ens_softmax_pvtv2",
                "mc_dropout_pvtv2",
                "nnunetv2_2d",
                "edl_resnet34",
                "softmax_resnet34",
            ) if v in variants
        ]
        h6_md = ["Method", "ECE_G", "Brier_G", "NLL_G", "ECE_ROI", "Brier_ROI", "NLL_ROI", "Max p_bar", "Bg u"]
        r6_md: list[list[str]] = []
        r6_tex: list[list[str]] = []
        best_ece_r = min(float(variants[v]["calibration"]["ece_roi"]) for v in cal_keys)
        best_nll_r = min(float(variants[v]["calibration"]["nll_roi"]) for v in cal_keys)
        for vkey in cal_keys:
            c = variants[vkey]["calibration"]
            eg, bg, ng = float(c["ece_global"]), float(c["brier_global"]), float(c["nll_global"])
            er, br, nr = float(c["ece_roi"]), float(c["brier_roi"]), float(c["nll_roi"])
            mp = float(c["max_p"])
            bgu = c.get("bg_vacuity_median")
            bgu_s = _fmt(bgu, 4) if (bgu is not None and variants[vkey].get("meta", {}).get("is_edl", False)) else "---"
            r6_md.append([display_method(vkey), f"{eg:.4f}", f"{bg:.4f}", f"{ng:.4f}", f"{er:.4f}", f"{br:.4f}", f"{nr:.4f}", f"{mp:.4f}", bgu_s])
            er_s = rf"\textbf{{{er:.4f}}}" if abs(er - best_ece_r) < 1e-6 else f"{er:.4f}"
            nr_s = rf"\textbf{{{nr:.4f}}}" if abs(nr - best_nll_r) < 1e-6 else f"{nr:.4f}"
            r6_tex.append([_lmethod(vkey), f"{eg:.4f}", f"{bg:.4f}", f"{ng:.4f}", er_s, f"{br:.4f}", nr_s, f"{mp:.4f}", bgu_s])

        md_sections.append("## Table 6: Calibration Metrics (Global vs. Fixed Dilated-GT ROI)\n" + _md_table(h6_md, r6_md) + "\n")
        mid_cal = {i for i, v in enumerate(cal_keys) if v in ("baseline_softmax_pvtv2", "mc_dropout_pvtv2", "edl_resnet34")}
        t6_note = (
            r"Calibration evaluated on 100\% of test pixels ($40.8\times 10^6$ pixels across $N=623$ slices) globally ($G$) and within the fixed 10-pixel dilated ground-truth tumor neighborhood ($\mathcal{M}_{\mathrm{ROI}}$) using 10 uniform bins on $[0.5, 1.0]$. "
            r"Max $\bar{p}$ denotes the maximum predicted confidence; Bg $u$ is the median background evidential vacuity outside $\mathcal{M}_{\mathrm{ROI}}$ (confirming the Dirichlet confidence cap $\max\bar{p} \le 1 - u/2$, Eq.~\ref{eq:conf_cap}). "
            r"$^\dagger$Seed~123 includes one collapsed fold (fold~3, vacuity $0.408$ at epoch~1), illustrating multi-seed calibration sensitivity."
        )
        tp6 = latex_dir / "tab_calibration.tex"
        tp6.write_text(
            _usg_table(
                [r"\textbf{Method}", r"\textbf{$\mathrm{ECE}_G$}", r"\textbf{$\mathrm{Brier}_G$}", r"\textbf{$\mathrm{NLL}_G$}", r"\textbf{$\mathrm{ECE}_{\mathrm{ROI}}$}", r"\textbf{$\mathrm{Brier}_{\mathrm{ROI}}$}", r"\textbf{$\mathrm{NLL}_{\mathrm{ROI}}$}", r"\textbf{$\max\bar{p}$}", r"\textbf{Bg $u$}"],
                r6_tex,
                r"Calibration error (ECE), Brier score, and negative log-likelihood (NLL) globally ($G$) and on the fixed dilated-GT tumor ROI ($\mathcal{M}_{\mathrm{ROI}}$) on the clean BRISC test set.",
                "tab:calibration",
                tabnote=t6_note,
                col_spec="lrrrrrrrr",
                fontsize=r"\scriptsize",
                tabcolsep="3.2pt",
                midrules_before=mid_cal,
            ),
            encoding="utf-8",
        )
        written.append(tp6)

        # ------------------------------------------------------------------
        # MAIN TABLE 7: Pixel Error Detection, QU-BraTS, & Slice Selective Prediction
        # ------------------------------------------------------------------
        uq_specs = [
            ("full_edl_main", "H_total"),
            ("full_edl_main", "U_EDL"),
            ("full_edl_main", "U_Ens"),
            ("full_edl_main", "MI"),
            ("full_edl_main", "F_rank_dual"),
            ("deep_ens_edl_pvtv2", "H_total"),
            ("deep_ens_edl_pvtv2", "U_EDL"),
            ("baseline_softmax_pvtv2", "H_total"),
            ("baseline_softmax_pvtv2", "U_Ens"),
            ("baseline_softmax_pvtv2_ts_tumor", "H_total"),
            ("deep_ens_softmax_pvtv2", "H_total"),
            ("mc_dropout_pvtv2", "H_total"),
            ("nnunetv2_2d", "H_total"),
            ("edl_resnet34", "H_total"),
        ]
        h7_md = ["Method (Signal)", "ROI Err AUROC", "ROI Err AUPRC", "Bnd Err AUROC", "sUEO", "QU-BraTS", "AURC_w", "AURC_p", "Fail AUROC (<0.80)"]
        r7_md: list[list[str]] = []
        r7_tex: list[list[str]] = []
        valid_uq = [(v, s) for (v, s) in uq_specs if v in variants and s in variants[v]["selective_prediction"]["slice_predreg"]]
        best_aurc_p = min(float(variants[v]["selective_prediction"]["slice_predreg"][s]["aurc"]) for v, s in valid_uq)
        best_fail08 = max(float(variants[v]["selective_prediction"]["slice_predreg"][s]["failure_auroc_dice_lt_08"]) for v, s in valid_uq)
        best_qu = max(
            float(variants[v]["selective_prediction"]["qu_brats"][s]["qu_brats_score"])
            for v, s in valid_uq
            if s in variants[v]["selective_prediction"]["qu_brats"]
        )

        for vkey, skey in valid_uq:
            vd = variants[vkey]
            ed = vd["error_detection"]
            sp = vd["selective_prediction"]
            roi_e = ed["pixel_roi"].get(skey, {})
            bnd_e = ed["pixel_boundary"].get(skey, {})
            sueo_v = ed["sueo_mean"].get(skey)
            qu_v = sp["qu_brats"].get(skey, {}).get("qu_brats_score")
            sw = sp["slice_whole"].get(skey, {})
            spr = sp["slice_predreg"].get(skey, {})
            aw, ap = sw.get("aurc"), spr.get("aurc")
            f08 = spr.get("failure_auroc_dice_lt_08")

            r7_md.append([
                f"{display_method(vkey)} ({skey})",
                _fmt(roi_e.get("auroc")),
                _fmt(roi_e.get("auprc")),
                _fmt(bnd_e.get("auroc")),
                _fmt(sueo_v),
                _fmt(qu_v),
                _fmt(aw),
                _fmt(ap),
                _fmt(f08),
            ])
            ap_s = rf"\textbf{{{ap:.4f}}}" if ap is not None and abs(float(ap) - best_aurc_p) < 1e-6 else _fmt(ap)
            f08_s = rf"\textbf{{{f08:.4f}}}" if f08 is not None and abs(float(f08) - best_fail08) < 1e-6 else _fmt(f08)
            qu_s = rf"\textbf{{{qu_v:.4f}}}" if qu_v is not None and abs(float(qu_v) - best_qu) < 1e-6 else _fmt(qu_v)
            m_clean = _lmethod(vkey).replace(r"\textbf{", "").replace("}", "") if vkey == "full_edl_main" else _lmethod(vkey)
            sig_l = LATEX_SIGNAL_NAMES.get(skey, skey)
            row_lbl = rf"\textbf{{Full EDL (5-fold CV)}} ({sig_l})" if vkey == "full_edl_main" else f"{m_clean} ({sig_l})"
            r7_tex.append([
                row_lbl,
                _fmt(roi_e.get("auroc")),
                _fmt(roi_e.get("auprc")),
                _fmt(bnd_e.get("auroc")),
                _fmt(sueo_v),
                qu_s,
                _fmt(aw),
                ap_s,
                f08_s,
            ])

        md_sections.append("## Table 7: Pixel Error Detection, QU-BraTS, & Slice Selective Prediction\n" + _md_table(h7_md, r7_md) + "\n")
        mid_uq = {i for i, (v, s) in enumerate(valid_uq) if (v, s) in (("deep_ens_edl_pvtv2", "H_total"), ("baseline_softmax_pvtv2", "H_total"), ("mc_dropout_pvtv2", "H_total"))}
        t7_note = (
            r"Pixel error detection is evaluated without subsampling across 100\% of test pixels inside $\mathcal{M}_{\mathrm{ROI}}$ (base error rate $10.63\%$ for Full EDL) and the 5-pixel boundary band ($\mathcal{M}_{\mathrm{bnd}}$). "
            r"$F_{\mathrm{rank}}$ is evaluated at the slice level only (combining rank-normalized $U_{\mathrm{EDL}}$ and $U_{\mathrm{Ens}}$). "
            r"$\mathrm{AURC}_w$ and $\mathrm{AURC}_p$ report slice-level Area Under the Risk--Coverage curve ($1 - \text{per-image Dice}$, lower is better) under \texttt{whole} and \texttt{predreg} aggregations (Full EDL Oracle $\mathrm{AURC} = 0.0888$, Random $= 0.1744$); "
            r"Fail AUROC ($<0.80$) measures detection of slices with $\mathrm{Dice} < 0.80$ using \texttt{predreg} aggregation."
        )
        tp7 = latex_dir / "tab_uq_selective.tex"
        tp7.write_text(
            _usg_table(
                [r"\textbf{Method (Signal)}", r"\textbf{ROI AUROC}", r"\textbf{ROI AUPRC}", r"\textbf{Bnd AUROC}", r"\textbf{sUEO}", r"\textbf{QU-BraTS}", r"\textbf{$\mathrm{AURC}_w$}", r"\textbf{$\mathrm{AURC}_p$}", r"\textbf{Fail $<0.80$}"],
                r7_tex,
                r"100\%-pixel error detection, QU-BraTS uncertainty quality score, and slice-level selective prediction on the clean BRISC test set ($N = 623$).",
                "tab:uq_selective",
                tabnote=t7_note,
                col_spec="lrrrrrrrr",
                fontsize=r"\scriptsize",
                tabcolsep="2.8pt",
                midrules_before=mid_uq,
            ),
            encoding="utf-8",
        )
        written.append(tp7)

        # ------------------------------------------------------------------
        # SUPPLEMENTARY TABLE S6: Stratification + M=1..5 + Pairwise Stats
        # ------------------------------------------------------------------
        fe_seg = variants.get("full_edl_main", {}).get("segmentation", {})
        s6_rows: list[list[str]] = []
        # Part A: 3-way stratification for Full EDL
        for grp_lbl, grp_key, map_names in (
            ("Tumor", "by_tumor_type", {"gl": "Glioma", "me": "Meningioma", "pi": "Pituitary"}),
            ("Plane", "by_plane", {"ax": "Axial", "co": "Coronal", "sa": "Sagittal"}),
            ("Size", "by_size_tertile", {"small": "Small tertile", "medium": "Medium tertile", "large": "Large tertile"}),
        ):
            subd = fe_seg.get(grp_key, {})
            for k, pretty in map_names.items():
                if k in subd:
                    d = subd[k]
                    s6_rows.append([
                        f"{grp_lbl}: {pretty}",
                        str(d["n"]),
                        rf"{d['dice_mean']:.4f} $\pm$ {d['dice_sd']:.4f}",
                        f"{d['dice_median']:.4f} [{d['dice_iqr']:.4f}]",
                        f"{d['pooled_dice']:.4f}",
                        f"{d['hd95_px_median']:.2f}",
                        rf"{d['n_dice_lt_05']} ({d['pct_dice_lt_05']:.2f}\%)",
                    ])
        # Ensemble-size ablation note + Pairwise table below in same file
        ens_ab = fe_seg.get("ensemble_size_ablation", {})
        sref = fe_seg.get("single_model_reference", {})
        ens_str = ", ".join(f"$M={k}$: {v:.4f}" for k, v in sorted(ens_ab.items(), key=lambda x: int(x[0])))
        s6_strat_tex = _supp_table(
            [r"\textbf{Stratum (Full EDL, 5-fold CV)}", r"\textbf{$n$}", r"\textbf{Per-Image Dice}", r"\textbf{Med.\ [IQR]}", r"\textbf{Pooled Dice}", r"\textbf{HD95 (px)}", r"\textbf{Dice $<0.50$}"],
            s6_rows,
            r"Three-way stratified clean-test performance of Full EDL (5-fold CV) by tumor type, anatomical plane, and lesion-area tertile ($N = 623$).",
            "tab:s6_strat",
            note=(
                rf"Ensemble-size ablation ($M = 1 \dots 5$): {ens_str} "
                rf"(single-member mean {sref.get('mean_across_members', 0):.4f} $\pm$ {sref.get('sd_across_members', 0):.4f}; "
                rf"5-fold ensemble vs.\ single-member gain $+{sref.get('ensemble_vs_single_mean_wilcoxon', {}).get('mean_diff', 0):.4f}$, "
                rf"Wilcoxon $p =$ {_fmt_p(sref.get('ensemble_vs_single_mean_wilcoxon', {}).get('p_value'))})."
            ),
            col_spec="lrrrrrr",
            midrules_before={3, 6},
        )
        pw_rows: list[list[str]] = []
        pw_labels = {
            "full_edl_main_vs_baseline_softmax_pvtv2": "Full EDL vs. Softmax (CV-5)",
            "full_edl_main_vs_nnunetv2_2d": "Full EDL vs. 2D nnU-Net v2",
            "full_edl_main_vs_deep_ens_edl_pvtv2": "Full EDL vs. EDL Deep Ens.",
            "baseline_softmax_pvtv2_vs_deep_ens_softmax_pvtv2": "Softmax CV-5 vs. Deep Ens.",
            "full_edl_main_vs_edl_resnet34": "Full EDL vs. ResNet-34 EDL",
        }
        for pk, pnice in pw_labels.items():
            if pk in pw:
                p = pw[pk]
                w = p["dice_wilcoxon"]
                b = p["dice_paired_bootstrap"]
                cb = p["dice_cluster_bootstrap"]
                t = p["dice_tost"]
                pw_rows.append([
                    pnice,
                    f"{w['mean_diff']:+.4f}",
                    f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]",
                    f"[{cb['ci_low']:+.4f}, {cb['ci_high']:+.4f}]",
                    _fmt_p(p["dice_wilcoxon_holm_p"]),
                    f"{'Yes' if t['t_tost']['equivalent'] else 'No'} ({_fmt_p(t['t_tost']['p_tost'])})",
                    f"{'Yes' if t['wilcoxon_tost']['equivalent'] else 'No'} ({_fmt_p(t['wilcoxon_tost']['p_tost'])})",
                ])
        s6_pw_tex = _supp_table(
            [r"\textbf{Comparison}", r"\textbf{$\Delta$}", r"\textbf{95\% Boot CI}", r"\textbf{95\% Cluster CI}", r"\textbf{Holm $p$}", r"\textbf{TOST-$t$}", r"\textbf{TOST-W}"],
            pw_rows,
            r"Complete pairwise statistical significance and equivalence tests (TOST margin $\Delta = \pm 0.010$ Dice) on the clean BRISC test set ($N = 623$ slices, $344$ clusters).",
            "tab:s6_pairwise",
            note=r"Cluster bootstrap resamples $344$ independent MobileNetV3 clusters ($2{,}000$ replicates). Holm $p$ reports step-down Holm--Bonferroni-adjusted Wilcoxon signed-rank $p$-values across the five prespecified comparisons.",
            col_spec="lrrrrrr",
            fontsize=r"\scriptsize",
            tabcolsep="1.8pt",
        )
        tp_s6 = supp_dir / "tab_s6_strat_and_stats.tex"
        tp_s6.write_text(s6_strat_tex + "\n" + s6_pw_tex, encoding="utf-8")
        written.append(tp_s6)

        # ------------------------------------------------------------------
        # SUPPLEMENTARY TABLE S8: Inter-Signal & Image-Level Correlations
        # ------------------------------------------------------------------
        ic = variants.get("full_edl_main", {}).get("error_detection", {}).get("image_level_correlations", {})
        vs_r = ic.get("vs_risk_1_minus_dice", {})
        s8_rows: list[list[str]] = []
        sig_corr_list = [
            ("H_total_whole", r"$H$ (\texttt{whole})"),
            ("U_EDL_whole", r"$U_{\mathrm{EDL}}$ (\texttt{whole})"),
            ("U_Ens_whole", r"$U_{\mathrm{Ens}}$ (\texttt{whole})"),
            ("MI_whole", r"$\mathrm{MI}$ (\texttt{whole})"),
            ("H_total_predreg", r"$H$ (\texttt{predreg})"),
            ("U_EDL_predreg", r"$U_{\mathrm{EDL}}$ (\texttt{predreg})"),
            ("U_Ens_predreg", r"$U_{\mathrm{Ens}}$ (\texttt{predreg})"),
            ("MI_predreg", r"$\mathrm{MI}$ (\texttt{predreg})"),
        ]
        for sk, slbl in sig_corr_list:
            if sk in vs_r:
                c = vs_r[sk]
                bsz = c.get("by_size_tertile", {})
                s8_rows.append([
                    slbl,
                    _fmt(c.get("spearman_vs_risk")),
                    _fmt(c.get("partial_spearman_ctrl_gt_area")),
                    _fmt(c.get("partial_spearman_ctrl_pred_area")),
                    _fmt(bsz.get("small")),
                    _fmt(bsz.get("medium")),
                    _fmt(bsz.get("large")),
                ])
        mat = ic.get("inter_signal_spearman_matrix", {})
        mat_sigs = ["H_total_predreg", "H_expected_predreg", "MI_predreg", "U_Ens_predreg", "U_EDL_predreg"]
        mat_hdrs = [r"\textbf{Signal (\texttt{predreg})}", r"\textbf{$H$}", r"\textbf{$\bar{H}$}", r"\textbf{$\mathrm{MI}$}", r"\textbf{$U_{\mathrm{Ens}}$}", r"\textbf{$U_{\mathrm{EDL}}$}"]
        mat_nice = {
            "H_total_predreg": r"$H$",
            "H_expected_predreg": r"$\bar{H}$",
            "MI_predreg": r"$\mathrm{MI}$",
            "U_Ens_predreg": r"$U_{\mathrm{Ens}}$",
            "U_EDL_predreg": r"$U_{\mathrm{EDL}}$",
        }
        m_rows: list[list[str]] = []
        for s1 in mat_sigs:
            if s1 in mat:
                m_rows.append([mat_nice[s1]] + [_fmt(mat[s1].get(s2)) for s2 in mat_sigs])
        tp_s8 = supp_dir / "tab_s8_correlations.tex"
        s8_a = _supp_table(
            [r"\textbf{Signal (Full EDL)}", r"\textbf{Raw $\rho$}", r"\textbf{Partial $\rho$ (GT area)}", r"\textbf{Partial $\rho$ (Pred area)}", r"\textbf{Small $\rho$}", r"\textbf{Med.\ $\rho$}", r"\textbf{Large $\rho$}"],
            s8_rows,
            r"Slice-level Spearman correlation ($\rho$) between aggregated uncertainty and segmentation risk ($1 - \mathrm{Dice}$), controlling for lesion area ($N = 623$).",
            "tab:s8_risk_corr",
            note=r"All raw and partial Spearman correlations are highly significant ($p < 10^{-25}$). Partial Spearman removes lesion-area confounding, demonstrating strong rank correlation within every lesion-size tertile.",
            col_spec="lrrrrrr",
            midrules_before={4},
        )
        s8_b = _supp_table(
            mat_hdrs,
            m_rows,
            r"Inter-signal Spearman rank correlation matrix across predicted-region (\texttt{predreg}) uncertainty summaries for Full EDL ($N = 623$).",
            "tab:s8_inter_corr",
            note=r"Note the near-unity correlation between $\mathrm{MI}$ and $U_{\mathrm{Ens}}$ ($\rho = 0.9998$) and between $\bar{H}$ and $U_{\mathrm{EDL}}$ ($\rho = 0.9962$), whereas $U_{\mathrm{EDL}}$ and $U_{\mathrm{Ens}}$ correlate moderately ($\rho = 0.6542$), indicating partial non-redundancy rather than statistical independence.",
            col_spec="lrrrrr",
        )
        tp_s8.write_text(s8_a + "\n" + s8_b, encoding="utf-8")
        written.append(tp_s8)

    # ------------------------------------------------------------------
    # MAIN TABLE 8 + SUPPLEMENTARY TABLE S7: Shifts, no_tumor, Cross-Plane, BraTS 2021
    # ------------------------------------------------------------------
    shifts_path = shdir / "shifts_and_external_summary.json"
    if shifts_path.exists():
        sh = json.loads(shifts_path.read_text(encoding="utf-8"))
        sbv = sh.get("shifts_by_variant", {})
        nt = sh.get("no_tumor", {})
        br = sh.get("brats2021", {})
        cp = sh.get("cross_plane", {})

        v4 = ["full_edl_main", "deep_ens_edl_pvtv2", "baseline_softmax_pvtv2", "mc_dropout_pvtv2"]
        v4 = [v for v in v4 if v in sbv]

        curated_shifts = [
            ("gaussian_sigma_0.20", r"Gaussian ($\sigma{=}0.20$)"),
            ("gaussian_sigma_0.50", r"Gaussian ($\sigma{=}0.50$)"),
            ("mri_bias_field_severe", "MRI Bias Field (Severe)"),
            ("mri_motion_moderate", "MRI Motion (Moderate)"),
            ("mri_ghosting_severe", "MRI Ghosting (Severe)"),
            ("mri_spike_severe", "MRI Spike (Severe)"),
            ("resolution_down_4x", r"Resolution Down ($4\times$)"),
        ]
        r8_tex: list[list[str]] = []
        r8_md: list[list[str]] = []
        for sk, slbl in curated_shifts:
            row_t = [slbl]
            row_m = [sk]
            for v in v4:
                s = sbv[v][sk]
                d = float(s["shifted_per_image_dice_mean"])
                sig_k = "U_EDL_whole" if "U_EDL_whole" in s else "H_total_whole"
                auc = float(s[sig_k]["auroc"])
                row_t.append(f"{d:.4f} / {auc:.4f}")
                row_m.append(f"{d:.4f} / {auc:.4f}")
            r8_tex.append(row_t)
            r8_md.append(row_m)

        # no_tumor row
        if nt:
            nt_t = [r"\texttt{no\_tumor} ($N{=}1{,}197$, FPR / AUROC)"]
            nt_m = ["no_tumor (FPR% / AUROC)"]
            for v in v4:
                dnt = nt[v]
                fpr = 100.0 * float(dnt["slice_fpr"])
                sig_k = "U_EDL" if "U_EDL" in dnt["signals"] else "H_total"
                auc = float(dnt["signals"][sig_k]["auroc_fp_vs_tn"])
                nt_t.append(rf"{fpr:.2f}\% / {auc:.4f}")
                nt_m.append(f"{fpr:.2f}% / {auc:.4f}")
            r8_tex.append(nt_t)
            r8_md.append(nt_m)

        # BraTS 2021 rows
        if br:
            for seq, seql in (("t1ce", r"BraTS 2021 T1CE ($N{=}295$)"), ("flair", r"BraTS 2021 FLAIR ($N{=}295$)"), ("t2", r"BraTS 2021 T2 ($N{=}295$)")):
                bt = [seql]
                bm = [f"BraTS {seq.upper()}"]
                for v in v4:
                    b = br[v][seq]
                    d = float(b["per_image_dice_mean"])
                    auc = float(b["ood_auroc_H_total_whole"])
                    bt.append(f"{d:.4f} / {auc:.4f}")
                    bm.append(f"{d:.4f} / {auc:.4f}")
                r8_tex.append(bt)
                r8_md.append(bm)

        h8_md = ["Shift / External Regime (Dice / OOD AUROC)"] + [display_method(v) for v in v4]
        md_sections.append("## Table 8: Robustness, no_tumor FPR, & Zero-Shot BraTS 2021 Summary\n" + _md_table(h8_md, r8_md) + "\n")
        t8_note = (
            r"Each cell reports shifted per-image Dice / slice-level OOD detection AUROC (\texttt{whole}-slice aggregation). "
            r"For synthetic/MRI shifts and \texttt{no\_tumor}, EDL columns report $U_{\mathrm{EDL}}$ AUROC while Softmax and MC Dropout report $H$ AUROC; "
            r"for BraTS 2021 (148 patients, 885 slices, 0 overlap with BRISC, $\max\cos = 0.7158 < 0.85$), all columns report $H$ AUROC for uniform comparison ($U_{\mathrm{EDL}}$ achieves $0.7152$ on FLAIR and $0.8049$ on T2). "
            r"Paired DeLong tests confirm $U_{\mathrm{EDL}}$ significantly outperforms $U_{\mathrm{Ens}}$ under MRI motion ($p = 6.3\times 10^{-20}$ at moderate), $4\times$ downsampling ($p = 3.1\times 10^{-6}$), and Gaussian $\sigma=0.20$ ($p = 8.5\times 10^{-6}$). "
            r"Full 21-shift and 3$\times$3 cross-plane matrices (off-diagonal mean Dice $0.6458$, $-15.56$~pp) appear in Tables~S8--S9."
        )
        tp8 = latex_dir / "tab_shifts_external.tex"
        tp8.write_text(
            _usg_table(
                [r"\textbf{Regime (Per-Image Dice / OOD AUROC)}", r"\textbf{Full EDL (CV-5)}", r"\textbf{Full EDL (Deep Ens.)}", r"\textbf{Baseline Softmax}", r"\textbf{MC Dropout}"],
                r8_tex,
                r"Robustness under Gaussian noise, realistic TorchIO MRI artifacts, tumor-free (\texttt{no\_tumor}) false-positive stress testing, and zero-shot external BraTS 2021 validation.",
                "tab:shifts_external",
                tabnote=t8_note,
                col_spec="lrrrr",
                fontsize=r"\scriptsize",
                tabcolsep="3.8pt",
                midrules_before={2, 7, 8},
            ),
            encoding="utf-8",
        )
        written.append(tp8)

        # Supplementary Table S7: Complete 21 shifts + Cross-Plane 3x3
        shift_pretty = {
            "gaussian_sigma_0.05": r"Gaussian ($\sigma{=}0.05$)",
            "gaussian_sigma_0.10": r"Gaussian ($\sigma{=}0.10$)",
            "gaussian_sigma_0.20": r"Gaussian ($\sigma{=}0.20$)",
            "gaussian_sigma_0.50": r"Gaussian ($\sigma{=}0.50$)",
            "mri_bias_field_mild": "MRI Bias Field (Mild)",
            "mri_bias_field_moderate": "MRI Bias Field (Moderate)",
            "mri_bias_field_severe": "MRI Bias Field (Severe)",
            "mri_motion_mild": "MRI Motion (Mild)",
            "mri_motion_moderate": "MRI Motion (Moderate)",
            "mri_motion_severe": "MRI Motion (Severe)",
            "mri_ghosting_mild": "MRI Ghosting (Mild)",
            "mri_ghosting_moderate": "MRI Ghosting (Moderate)",
            "mri_ghosting_severe": "MRI Ghosting (Severe)",
            "mri_spike_mild": "MRI Spike (Mild)",
            "mri_spike_moderate": "MRI Spike (Moderate)",
            "mri_spike_severe": "MRI Spike (Severe)",
            "contrast_gamma_0.5": r"Contrast Gamma ($\gamma{=}0.5$)",
            "contrast_gamma_1.5": r"Contrast Gamma ($\gamma{=}1.5$)",
            "contrast_gamma_2.0": r"Contrast Gamma ($\gamma{=}2.0$)",
            "resolution_down_2x": r"Resolution Down ($2\times$)",
            "resolution_down_4x": r"Resolution Down ($4\times$)",
        }
        all_shifts = list(sbv["full_edl_main"].keys()) if "full_edl_main" in sbv else []
        s7a_rows: list[list[str]] = []
        for sk in all_shifts:
            fe = sbv["full_edl_main"][sk]
            de = sbv["deep_ens_edl_pvtv2"][sk]
            bs = sbv["baseline_softmax_pvtv2"][sk]
            mc = sbv["mc_dropout_pvtv2"][sk]
            dl = fe.get("delong_tests", {}).get("U_EDL_whole_vs_U_Ens_whole", {})
            s7a_rows.append([
                shift_pretty.get(sk, sk.replace("_", " ").title()),
                f"{fe['shifted_per_image_dice_mean']:.4f}",
                f"{fe['U_EDL_whole']['auroc']:.4f}",
                f"{fe['U_Ens_whole']['auroc']:.4f}",
                f"{fe['H_total_whole']['auroc']:.4f}",
                f"{de['U_EDL_whole']['auroc']:.4f}",
                f"{bs['H_total_whole']['auroc']:.4f}",
                f"{mc['H_total_whole']['auroc']:.4f}",
                _fmt_p(dl.get("p_value")),
            ])
        s7a = _supp_table(
            [r"\textbf{Shift (21 Conditions)}", r"\textbf{EDL Dice}", r"\textbf{EDL $U_{\mathrm{EDL}}$}", r"\textbf{EDL $U_{\mathrm{Ens}}$}", r"\textbf{EDL $H$}", r"\textbf{DE-EDL $U_{\mathrm{EDL}}$}", r"\textbf{Soft.\ $H$}", r"\textbf{MC $H$}", r"\textbf{DeLong $p$}"],
            s7a_rows,
            r"Complete 21-condition shift benchmark across Gaussian noise, TorchIO MRI artifacts (4 types $\times$ 3 severities), gamma contrast, and spatial downsampling ($N = 623$).",
            "tab:s7_all_shifts",
            note=r"DeLong $p$ tests paired AUROC difference between Full EDL $U_{\mathrm{EDL}}$ and $U_{\mathrm{Ens}}$ (\texttt{whole}-slice aggregation).",
            col_spec="lrrrrrrrr",
            tabcolsep="2.5pt",
            midrules_before={4, 16, 19},
        )
        cp_rows: list[list[str]] = []
        for ck, cv in cp.get("cells", {}).items():
            od = cv.get("off_plane_detection_auroc", {})
            cp_rows.append([
                ck.upper().replace("->", r" $\to$ "),
                str(cv["n_test"]),
                rf"{cv['ensemble_per_image_dice_mean']:.4f} $\pm$ {cv['ensemble_per_image_dice_sd']:.4f}",
                f"{cv['drop_vs_target_inplane_pp']:+.2f}",
                f"{cv['ece_roi']:.4f}",
                _fmt(od.get("U_EDL_whole")),
                _fmt(od.get("H_total_whole")),
                _fmt(od.get("H_total_predreg")),
                _fmt(od.get("MI_predreg")),
            ])
        s7b = _supp_table(
            [r"\textbf{Train $\to$ Test}", r"\textbf{$n$}", r"\textbf{Per-Image Dice}", r"\textbf{Drop (pp)}", r"\textbf{$\mathrm{ECE}_{\mathrm{ROI}}$}", r"\textbf{OOD $U_{\mathrm{EDL},w}$}", r"\textbf{OOD $H_w$}", r"\textbf{OOD $H_p$}", r"\textbf{OOD $\mathrm{MI}_p$}"],
            cp_rows,
            r"Complete $3\times 3$ cross-plane generalization and off-plane OOD detection matrix (3-fold plane-specific Full EDL ensembles).",
            "tab:s7_crossplane",
            note=rf"Off-diagonal mean per-image Dice is {cp.get('off_diagonal_mean_per_image_dice', 0):.4f} (mean target-relative drop {cp.get('off_diagonal_mean_drop_vs_target_pp', 0):+.2f}~pp). Subscripts $w$ and $p$ denote \texttt{{whole}} and \texttt{{predreg}} scopes.",
            col_spec="lrrrrrrrr",
            tabcolsep="2.8pt",
        )
        tp_s7 = supp_dir / "tab_s7_shifts_crossplane.tex"
        tp_s7.write_text(s7a + "\n" + s7b, encoding="utf-8")
        written.append(tp_s7)

        # ------------------------------------------------------------------
        # SUPPLEMENTARY TABLE S12: Extended UQ Diagnostics (QU-BraTS sub-components,
        # Pixel ROI 95% CIs, OOD AUPRC & FPR@95%TPR, MC Dropout milestones, Stage-2 epochs)
        # ------------------------------------------------------------------
        if test_suite_path.exists():
            # Part A: QU-BraTS sub-components + Pixel ROI Error Detection 95% CIs
            s12a_rows: list[list[str]] = []
            s12a_specs = [
                ("full_edl_main", "H_total", r"Full EDL (CV-5) ($H$)"),
                ("full_edl_main", "U_EDL", r"Full EDL (CV-5) ($U_{\mathrm{EDL}}$)"),
                ("full_edl_main", "U_Ens", r"Full EDL (CV-5) ($U_{\mathrm{Ens}}$)"),
                ("deep_ens_edl_pvtv2", "H_total", r"Full EDL (Deep Ens.) ($H$)"),
                ("baseline_softmax_pvtv2", "H_total", r"Baseline Softmax ($H$)"),
                ("baseline_softmax_pvtv2_ts_tumor", "H_total", r"Baseline + TS ($T_{\mathrm{tum}}$) ($H$)"),
                ("mc_dropout_pvtv2", "H_total", r"MC Dropout ($H$)"),
                ("nnunetv2_2d", "H_total", r"2D nnU-Net v2 ($H$)"),
            ]
            for vk, sk, lbl in s12a_specs:
                if vk in variants:
                    qb = variants[vk]["selective_prediction"]["qu_brats"].get(sk, {})
                    er = variants[vk]["error_detection"]["pixel_roi"].get(sk, {})
                    s12a_rows.append([
                        lbl,
                        _fmt(qb.get("qu_brats_score")),
                        _fmt(qb.get("auc_dsc")),
                        _fmt(qb.get("one_minus_auc_ftp")),
                        _fmt(qb.get("one_minus_auc_ftn")),
                        f"{_fmt(er.get('auroc'))} [{_fmt(er.get('auroc_ci95_low'))},{_fmt(er.get('auroc_ci95_high'))}]",
                        f"{_fmt(er.get('auprc'))} [{_fmt(er.get('auprc_ci95_low'))},{_fmt(er.get('auprc_ci95_high'))}]",
                    ])
            mc_ab = variants.get("mc_dropout_pvtv2", {}).get("segmentation", {}).get("ensemble_size_ablation", {})
            mc_str = ", ".join(f"$T={k}$: {v:.4f}" for k, v in sorted(mc_ab.items(), key=lambda x: int(x[0])))
            s12a = _supp_table(
                [r"\textbf{Method (Signal)}", r"\textbf{QU-BraTS}", r"\textbf{$\mathrm{AUC}_{\mathrm{DSC}}$}", r"\textbf{$1{-}\mathrm{FTP}$}", r"\textbf{$1{-}\mathrm{FTN}$}", r"\textbf{ROI AUROC [95\% CI]}", r"\textbf{ROI AUPRC [95\% CI]}"],
                s12a_rows,
                r"QU-BraTS sub-components ($\mathrm{AUC}_{\mathrm{DSC}}$, $1{-}\mathrm{AUC}_{\mathrm{FTP}}$, $1{-}\mathrm{AUC}_{\mathrm{FTN}}$) and 2{,}000-replicate image-level bootstrap 95\% CIs for 100\%-pixel $\mathcal{M}_{\mathrm{ROI}}$ error detection ($N = 623$).",
                "tab:s12_qubrats_ci",
                note=rf"MC Dropout ($T=20$) pass-count milestones: {mc_str}. Columns $1{{-}}\mathrm{{FTP}}$ and $1{{-}}\mathrm{{FTN}}$ abbreviate $1{{-}}\mathrm{{AUC}}_{{\mathrm{{FTP}}}}$ and $1{{-}}\mathrm{{AUC}}_{{\mathrm{{FTN}}}}$. Full EDL ($H$) achieves the highest $\mathrm{{AUC}}_{{\mathrm{{DSC}}}}$ ($0.8926$), while $1{{-}}\mathrm{{AUC}}_{{\mathrm{{FTN}}}}$ ($0.8387$) reflects its uniform background vacuity floor; $U_{{\mathrm{{Ens}}}}$ removes this floor ($1{{-}}\mathrm{{AUC}}_{{\mathrm{{FTN}}}} = 0.9937$), yielding the top composite QU-BraTS score ($0.9238$).",
                col_spec="lrrrrrr",
                tabcolsep="1.8pt",
            )
            # Part B: OOD AUPRC & FPR@95%TPR + Stage-2 per-fold convergence epochs
            ood_keys = [
                ("gaussian_sigma_0.20", r"Gaussian ($\sigma{=}0.20$)"),
                ("gaussian_sigma_0.50", r"Gaussian ($\sigma{=}0.50$)"),
                ("mri_bias_field_severe", "MRI Bias Field (Severe)"),
                ("mri_motion_moderate", "MRI Motion (Moderate)"),
                ("mri_ghosting_severe", "MRI Ghosting (Severe)"),
                ("mri_spike_severe", "MRI Spike (Severe)"),
                ("resolution_down_4x", r"Resolution Down ($4\times$)"),
            ]
            s12b_rows: list[list[str]] = []
            for sk, slbl in ood_keys:
                fe_u = sbv["full_edl_main"][sk]["U_EDL_whole"]
                fe_h = sbv["full_edl_main"][sk]["H_total_whole"]
                bs_h = sbv["baseline_softmax_pvtv2"][sk]["H_total_whole"]
                mc_h = sbv["mc_dropout_pvtv2"][sk]["H_total_whole"]
                s12b_rows.append([
                    slbl,
                    f"{fe_u['auprc']:.4f} / {fe_u['fpr_at_95tpr']:.4f}",
                    f"{fe_h['auprc']:.4f} / {fe_h['fpr_at_95tpr']:.4f}",
                    f"{bs_h['auprc']:.4f} / {bs_h['fpr_at_95tpr']:.4f}",
                    f"{mc_h['auprc']:.4f} / {mc_h['fpr_at_95tpr']:.4f}",
                ])
            # Collect Stage-2 per-fold best/trained epochs from runs/
            runs_dir = edir.parent / "runs"
            ep_notes: list[str] = []
            for rrel, rnice in (
                ("full_edl_main/seed_42", "Full EDL s42"),
                ("full_edl_main/seed_2026", "Full EDL s2026"),
                ("full_edl_main/seed_123", "Full EDL s123"),
                ("ablation_dice_digamma/seed_42", "Dice+Digamma"),
                ("ablation_dice_only/seed_42", "Dice-only"),
                ("mc_dropout_pvtv2/seed_42", "MC Dropout"),
                ("edl_resnet34/seed_42", "ResNet-34 EDL"),
                ("softmax_resnet34/seed_42", "ResNet-34 Softmax"),
            ):
                b_e, a_e = [], []
                for f in range(5):
                    fp = runs_dir / rrel / f"fold_{f}" / f"fold_{f}_summary.json"
                    if fp.exists():
                        fd = json.loads(fp.read_text(encoding="utf-8"))
                        b_e.append(str(int(fd["best_epoch"]) + 1))
                        a_e.append(str(int(fd["actual_epochs"])))
                if b_e:
                    ep_notes.append(f"{rnice}: best [{','.join(b_e)}] / trained [{','.join(a_e)}]")
            s12b = _supp_table(
                [r"\textbf{Shift (AUPRC / FPR@95)}", r"\textbf{Full EDL ($U_{\mathrm{EDL}}$)}", r"\textbf{Full EDL ($H$)}", r"\textbf{Baseline Softmax ($H$)}", r"\textbf{MC Dropout ($H$)}"],
                s12b_rows,
                r"Out-of-distribution detection AUPRC and $\mathrm{FPR@95\%TPR}$ (\texttt{whole}-slice aggregation) across representative synthetic and MRI-physics shifts ($N = 623$).",
                "tab:s12_ood_auprc_fpr",
                note="Stage-2 per-fold 1-indexed best / actual trained epochs (F1--F5): " + "; ".join(ep_notes) + ".",
                col_spec="lrrrr",
                tabcolsep="2.5pt",
            )
            tp_s12 = supp_dir / "tab_s12_extended_uq.tex"
            tp_s12.write_text(s12a + "\n" + s12b, encoding="utf-8")
            written.append(tp_s12)

    # ------------------------------------------------------------------
    # MAIN TABLE 9: Compute & Latency Benchmark
    # ------------------------------------------------------------------
    bench_path = edir / "compute_benchmark.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        h9_md = ["Model", "Params (M)", "GFLOPs", "Single bs=1 (ms)", "5-Ens bs=1 (ms)", "5-Ens bs=16 (ms)", "E2E bs=1 (ms)", "150-Slice Vol (bs=16 / E2E, s)"]
        r9_md: list[list[str]] = []
        r9_tex: list[list[str]] = []
        for mkey, bm in bench.items():
            mo1 = bm.get("model_only", {}).get("bs_1", {})
            mo16 = bm.get("model_only", {}).get("bs_16", {})
            e2e = bm.get("end_to_end_bs1_ensemble", {})
            v150_16 = mo16.get("ensemble_sec_per_150_slice_vol")
            v150_e2e = e2e.get("sec_per_150_slice_vol")
            v200_16 = mo16.get("ensemble_sec_per_200_slice_vol")
            v200_e2e = e2e.get("sec_per_200_slice_vol")
            r9_md.append([
                display_method(mkey),
                _fmt(bm.get("n_params_millions"), 2),
                _fmt(bm.get("gflops"), 2),
                _fmt(mo1.get("single_ms_per_slice_mean"), 2),
                _fmt(mo1.get("ensemble_ms_per_slice_mean"), 2),
                _fmt(mo16.get("ensemble_ms_per_slice_mean"), 2),
                _fmt(e2e.get("ms_per_slice_mean"), 2),
                f"{_fmt(v150_16, 2)} / {_fmt(v150_e2e, 2)}",
            ])
            r9_tex.append([
                _lmethod(mkey),
                _fmt(bm.get("n_params_millions"), 2),
                _fmt(bm.get("gflops"), 2),
                _fmt(mo1.get("single_ms_per_slice_mean"), 2),
                _fmt(mo1.get("ensemble_ms_per_slice_mean"), 2),
                _fmt(mo16.get("ensemble_ms_per_slice_mean"), 2),
                _fmt(e2e.get("ms_per_slice_mean"), 2),
                f"{_fmt(v150_16, 2)} / {_fmt(v150_e2e, 2)}",
                f"{_fmt(v200_16, 2)} / {_fmt(v200_e2e, 2)}",
            ])
        md_sections.append("## Table 9: Computational Complexity & Standardized Tesla T4 GPU Latency\n" + _md_table(h9_md, r9_md) + "\n")
        t9_note = (
            r"Measured on a single NVIDIA Tesla T4 (16~GB VRAM, PyTorch~2.11.0+cu130, AMP FP16, input $256\times 256\times 3$) with 50 warm-up and 200 CUDA-synchronized timed runs via \texttt{fvcore}. "
            r"Volume times compare batched 5-fold inference (\texttt{bs=16}, model-only) against end-to-end single-slice inference (\texttt{bs=1}, including preprocessing and uncertainty map computation). "
            r"MC Dropout ($T{=}20$) scales single-model cost by $4\times$ relative to a 5-fold ensemble."
        )
        tp9 = latex_dir / "tab_compute.tex"
        tp9.write_text(
            _usg_table(
                [r"\textbf{Model}", r"\textbf{Params (M)}", r"\textbf{GFLOPs}", r"\textbf{1-Mod.\ bs=1}", r"\textbf{5-Ens.\ bs=1}", r"\textbf{5-Ens.\ bs=16}", r"\textbf{E2E bs=1}", r"\textbf{150-Sl.\ (s)}", r"\textbf{200-Sl.\ (s)}"],
                r9_tex,
                r"Computational complexity and standardized Tesla T4 GPU inference latency (ms/slice unless noted) for single models and 5-fold ensembles.",
                "tab:compute",
                tabnote=t9_note,
                col_spec="lrrrrrrrr",
                fontsize=r"\scriptsize",
                tabcolsep="3.0pt",
            ),
            encoding="utf-8",
        )
        written.append(tp9)

    md_path = odir / "tables.md"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    written.append(md_path)
    return written
