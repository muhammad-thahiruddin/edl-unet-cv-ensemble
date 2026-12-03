"""Single-source-of-truth Markdown and LaTeX (`booktabs` / `table*`) table generator (R1, R2, R10-R19)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brain_uq.viz.style import display_method


def _fmt(val: Any, nd: int = 4) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
        if f != f:  # NaN
            return "—"
        return f"{f:.{nd}f}"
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


def _latex_table(
    headers: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
    wide: bool = False,
) -> str:
    env = "table*" if wide else "table"
    col_spec = "l" + "r" * (len(headers) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")
    body = "\n".join(" & ".join(esc(c) for c in r) + r" \\" for r in rows)
    return (
        f"\\begin{{{env}}}[t]\n"
        f"\\centering\n"
        f"\\caption{{{esc(caption)}}}\n"
        f"\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\toprule\n"
        f"{' & '.join(esc(h) for h in headers)} \\\\\n"
        f"\\midrule\n"
        f"{body}\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"\\end{{{env}}}\n"
    )


def generate_all_tables(
    eval_dir: Path | str,
    splits_dir: Path | str,
    out_dir: Path | str,
) -> list[Path]:
    """Generate Markdown summary + individual LaTeX tables directly from evaluation JSONs."""
    edir = Path(eval_dir)
    sdir = Path(splits_dir)
    odir = Path(out_dir)
    latex_dir = odir / "tables_latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    md_sections: list[str] = ["# Auto-Generated Paper Tables (`brain_uq` v2)\n"]
    written: list[Path] = []

    # Table 1b: Official BRISC Leakage Audit (R6 / R17)
    leak_path = sdir / "official_leakage_audit.json"
    if leak_path.exists():
        leak = json.loads(leak_path.read_text(encoding="utf-8"))
        headers = ["Model (v1)", "Subset", "n", "Per-Image Dice", "Median [IQR]", "Pooled Dice", "Mean U_Ens"]
        rows = []
        for mkey, label in (("v1_full_edl", "Full EDL (v1)"), ("v1_baseline_softmax", "Baseline Softmax (v1)")):
            imp = leak.get("v1_leakage_impact", {}).get(mkey, {})
            for skey, sname in (
                ("all_official_test", "All Official Test"),
                ("leaked_exact_or_hflip", "Leaked Exact/HFlip"),
                ("non_exact_copies", "Non-Exact"),
                ("cleanest_emb_lt_090", "Cleanest (cos < 0.90)"),
            ):
                if skey in imp:
                    d = imp[skey]
                    rows.append([
                        label,
                        sname,
                        str(d["n"]),
                        f"{_fmt(d['per_image_dice_mean'])} ± {_fmt(d['per_image_dice_sd'])}",
                        f"{_fmt(d['per_image_dice_median'])} [{_fmt(d['per_image_dice_iqr'])}]",
                        _fmt(d["pooled_dice"]),
                        _fmt(d["u_ens_mean"], 6),
                    ])
        md_sections.append("## Table 1b: Official BRISC Split Leakage Audit\n" + _md_table(headers, rows) + "\n")
        tp = latex_dir / "table_1b_leakage_audit.tex"
        tp.write_text(
            _latex_table(headers, rows, "Empirical impact of official BRISC split leakage on v1 models.", "tab:leakage_audit", wide=True),
            encoding="utf-8",
        )
        written.append(tp)

    # Table 3 (wide table*): Main Segmentation & Boundary Benchmark (R10, R11, R17)
    test_suite_path = edir / "test_suite_summary.json"
    if test_suite_path.exists():
        ts = json.loads(test_suite_path.read_text(encoding="utf-8"))
        variants = ts.get("variants", {})

        # Segmentation table
        h3 = ["Method", "Per-Image Dice", "Median [IQR]", "Pooled Dice", "Per-Image IoU", "HD95 (px) [n_empty]", "Dice < 0.5"]
        r3 = []
        for vkey, vdata in variants.items():
            ov = vdata.get("segmentation", {}).get("overall", {})
            r3.append([
                display_method(vkey),
                f"{_fmt(ov.get('dice_mean'))} ± {_fmt(ov.get('dice_sd'))}",
                f"{_fmt(ov.get('dice_median'))} [{_fmt(ov.get('dice_iqr'))}]",
                _fmt(ov.get("pooled_dice")),
                f"{_fmt(ov.get('iou_mean'))} ± {_fmt(ov.get('iou_sd'))}",
                f"{_fmt(ov.get('hd95_px_mean'), 2)} [{ov.get('n_empty_pred', 0)}]",
                f"{ov.get('n_dice_lt_05', 0)} ({_fmt(ov.get('pct_dice_lt_05'), 1)}%)",
            ])
        md_sections.append("## Table 3: Main Segmentation Accuracy & Boundary Metrics\n" + _md_table(h3, r3) + "\n")
        tp3 = latex_dir / "table_3_segmentation.tex"
        tp3.write_text(
            _latex_table(h3, r3, "Segmentation accuracy and boundary metrics on the deduplicated cluster-disjoint BRISC test split.", "tab:segmentation", wide=True),
            encoding="utf-8",
        )
        written.append(tp3)

        # Table 4: Calibration (R12)
        h4 = ["Method", "ECE_G", "ECE_ROI (Fixed)", "Brier_G", "Brier_ROI", "NLL_G", "NLL_ROI", "Max p_bar"]
        r4 = []
        for vkey, vdata in variants.items():
            cal = vdata.get("calibration", {})
            r4.append([
                display_method(vkey),
                _fmt(cal.get("ece_global")),
                _fmt(cal.get("ece_roi")),
                _fmt(cal.get("brier_global")),
                _fmt(cal.get("brier_roi")),
                _fmt(cal.get("nll_global")),
                _fmt(cal.get("nll_roi")),
                _fmt(cal.get("max_p")),
            ])
        md_sections.append("## Table 4: Calibration Metrics (Global & Fixed Dilated-GT ROI)\n" + _md_table(h4, r4) + "\n")
        tp4 = latex_dir / "table_4_calibration.tex"
        tp4.write_text(
            _latex_table(h4, r4, "Calibration metrics (ECE, Brier score, and NLL) globally and on fixed dilated ground-truth ROI.", "tab:calibration", wide=True),
            encoding="utf-8",
        )
        written.append(tp4)

        # Table 5: Selective Prediction & Error Detection (R13, R14)
        h5 = ["Method (Signal)", "QU-BraTS", "sUEO", "Pixel AUROC (ROI)", "AURC", "E-AURC", "Fail AUROC (<0.5)"]
        r5 = []
        for vkey, vdata in variants.items():
            sel = vdata.get("selective_prediction", {})
            err = vdata.get("error_detection", {})
            for skey, sres in sel.get("slice_whole", {}).items():
                qb = sel.get("qu_brats", {}).get(skey, {})
                er_roi = err.get("pixel_roi", {}).get(skey, {})
                su = err.get("sueo_mean", {}).get(skey)
                r5.append([
                    f"{display_method(vkey)} ({skey})",
                    _fmt(qb.get("qu_brats_score")),
                    _fmt(su),
                    _fmt(er_roi.get("auroc")),
                    _fmt(sres.get("aurc")),
                    _fmt(sres.get("e_aurc")),
                    _fmt(sres.get("failure_auroc_dice_lt_05")),
                ])
        md_sections.append("## Table 5: Selective Prediction (QU-BraTS, AURC) & Error Detection\n" + _md_table(h5, r5) + "\n")
        tp5 = latex_dir / "table_5_selective_uq.tex"
        tp5.write_text(
            _latex_table(h5, r5, "Pixel-level error detection, QU-BraTS score, and slice-level selective prediction.", "tab:selective_uq", wide=True),
            encoding="utf-8",
        )
        written.append(tp5)

    # Table 8: Compute Benchmark (R19)
    bench_path = edir / "compute_benchmark.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        h8 = ["Model", "Params (M)", "GFLOPs", "Single ms/slice (bs=1)", "5-Ens ms/slice (bs=1)", "E2E 5-Ens ms/slice", "Sec / 200-slice Vol"]
        r8 = []
        for mkey, bm in bench.items():
            mo = bm.get("model_only", {}).get("bs_1", {})
            e2e = bm.get("end_to_end_bs1_ensemble", {})
            r8.append([
                display_method(mkey),
                _fmt(bm.get("n_params_millions"), 2),
                _fmt(bm.get("gflops"), 2),
                _fmt(mo.get("single_ms_per_slice_mean"), 2),
                _fmt(mo.get("ensemble_ms_per_slice_mean"), 2),
                _fmt(e2e.get("ms_per_slice_mean"), 2),
                _fmt(e2e.get("sec_per_200_slice_vol"), 2),
            ])
        md_sections.append("## Table 8: Computational Complexity & Latency Benchmark\n" + _md_table(h8, r8) + "\n")
        tp8 = latex_dir / "table_8_compute.tex"
        tp8.write_text(
            _latex_table(h8, r8, "Computational complexity and standardized inference latency benchmark.", "tab:compute", wide=True),
            encoding="utf-8",
        )
        written.append(tp8)

    md_path = odir / "tables.md"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    written.append(md_path)
    return written
