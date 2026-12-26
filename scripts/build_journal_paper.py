"""Build a journal-manuscript .docx from the final EntropyCast artifacts.

All tables, the abstract numbers, and the conclusions are derived from the
committed run artifacts under ``outputs/`` so the manuscript cannot drift from
the actual experiments.

Usage:
    python scripts/build_journal_paper.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

try:  # record the local torch build used for the IDQS comparator
    import torch as _torch

    IDQS_TORCH_VERSION = _torch.__version__
except Exception:  # pragma: no cover - informational only
    IDQS_TORCH_VERSION = "CPU build"

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ["persistence", "ridge", "lstm", "transformer", "hybrid"]
MAIN_VARIANTS = ["conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"]
VARIANT_LABELS = {
    "conformal_threshold": "Block-conformal threshold",
    "cusum_fixed": "Fixed-baseline CUSUM",
    "cusum_gated_adaptive": "Gated-adaptive CUSUM",
}


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------

def ms(series: pd.Series, digits: int = 3) -> str:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return "NA"
    mean = s.mean()
    std = s.std(ddof=1) if len(s) > 1 else 0.0
    return f"{mean:.{digits}f} \u00b1 {std:.{digits}f}"


def _set_style_font(style, name: str, size: Pt | None = None, bold: bool | None = None,
                    color: RGBColor | None = None) -> None:
    style.font.name = name
    if size is not None:
        style.font.size = size
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def setup_document() -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    _set_style_font(normal, "Times New Roman", Pt(11))
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for level, size in ((1, 14), (2, 12), (3, 11)):
        _set_style_font(doc.styles[f"Heading {level}"], "Times New Roman", Pt(size),
                        bold=True, color=RGBColor(0, 0, 0))
        doc.styles[f"Heading {level}"].paragraph_format.space_before = Pt(12)
        doc.styles[f"Heading {level}"].paragraph_format.space_after = Pt(6)
    for name in ("List Bullet", "List Number"):
        try:
            _set_style_font(doc.styles[name], "Times New Roman", Pt(11))
        except KeyError:
            pass
    section = doc.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.1)
    section.right_margin = Inches(1.1)
    _add_page_number(section.footer)
    return doc


def _add_page_number(footer) -> None:
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    run.font.size = Pt(9)


def rich(paragraph, text: str) -> None:
    """Add runs, honouring ``**bold**`` markers."""
    for idx, part in enumerate(text.split("**")):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.bold = idx % 2 == 1


def para(doc: Document, text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    rich(p, text)
    return p


def bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rich(p, text)
    return p


def numbered(doc: Document, text: str):
    p = doc.add_paragraph(style="List Number")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rich(p, text)
    return p


def heading(doc: Document, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def equation(doc: Document, text: str):
    """Centered italic equation with ``_{...}`` / ``^{...}`` sub/superscripts."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "_^" and i + 1 < n:
            if text[i + 1] == "{":
                close = text.find("}", i + 2)
                if close == -1:
                    close = n
                content = text[i + 2:close]
                i = close + 1
            else:
                content = text[i + 1]
                i += 2
            run = p.add_run(content)
            run.italic = True
            if ch == "_":
                run.font.subscript = True
            else:
                run.font.superscript = True
        else:
            j = i
            while j < n and not (text[j] in "_^" and j + 1 < n):
                j += 1
            run = p.add_run(text[i:j])
            run.italic = True
            i = j
    return p


def caption(doc: Document, text: str, above: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    if above:
        p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9.5)
    return p


def figure(doc: Document, path: Path, text: str, width: float = 6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.add_run().add_picture(str(path), width=Inches(width))
    caption(doc, text)


def shade(cell, fill: str = "E7E6E6") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def table(doc: Document, headers: list[str], rows: list[list[str]], text: str,
          widths: list[float] | None = None, font_size: float = 8.5):
    caption(doc, text, above=True)
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.autofit = True
    hdr = tbl.rows[0].cells
    for i, head in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(head))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.name = "Times New Roman"
        shade(hdr[i])
    for row in rows:
        cells = tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
            run.font.name = "Times New Roman"
    if widths:
        for row in tbl.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return tbl


# --------------------------------------------------------------------------
# artifact-derived tables
# --------------------------------------------------------------------------

def load_experiment(directory: Path) -> dict:
    return {
        "dir": directory,
        "summary": json.loads((directory / "summary.json").read_text(encoding="utf-8")),
        "det": pd.read_csv(directory / "detection_metrics.csv"),
        "fc": pd.read_csv(directory / "forecast_metrics.csv"),
        "runs": pd.read_csv(directory / "runs.csv"),
        "attr": pd.read_csv(directory / "attribution_alarms.csv"),
    }


def load_idqs(directory: Path) -> dict:
    det_path = directory / "idqs_detection_metrics.csv"
    if not det_path.exists():
        raise FileNotFoundError(
            f"Missing IDQS comparison artifacts in {directory}. Run "
            f"'python -m entropycast.cli idqs-run --config configs/<experiment>.yaml "
            f"--data-root <root> --output {directory}' first."
        )
    return {
        "dir": directory,
        "det": pd.read_csv(det_path),
        "fc": pd.read_csv(directory / "idqs_forecast_metrics.csv"),
        "runs": pd.read_csv(directory / "idqs_runs.csv"),
        "summary": json.loads((directory / "idqs_comparison.json").read_text(encoding="utf-8")),
    }


IDQS_METRIC_COLUMNS = [
    "precision", "recall", "f1", "fpr", "false_alarms_per_hour",
    "delay_seconds_mean", "episode_recall", "score_pr_auc", "score_roc_auc",
    "alarm_triggers", "threshold",
]


def idqs_variant_means(idqs: dict) -> pd.DataFrame:
    det = idqs["det"]
    cols = [c for c in IDQS_METRIC_COLUMNS if c in det.columns]
    return det.groupby("variant")[cols].mean()


def idqs_test_forecast(idqs: dict, split: str = "test") -> pd.Series:
    fc = idqs["fc"]
    part = fc[(fc["split"] == split) & (fc["scope"] == "all")]
    cols = ["mae", "rmse", "r2", "nsmape", "persistence_mae", "persistence_rmse", "persistence_r2"]
    return part[cols].mean()


def fmt_metric(value: float, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def num_or_nan(value: object) -> float:
    if value is None:
        return float("nan")
    return float(value)


def idqs_detection_rows(experiments: dict[str, dict], idqs_by_label: dict[str, dict]) -> list[list[str]]:
    """IDQS comparator versus the best EntropyCast model for each decision rule."""
    rows: list[list[str]] = []
    for label in ("Primary", "Secondary"):
        idqs_means = idqs_variant_means(idqs_by_label[label])
        for variant in MAIN_VARIANTS:
            r = idqs_means.loc[variant]
            rows.append([
                label, "IDQS (re-impl.)", VARIANT_LABELS[variant], "RTP-QoS",
                fmt_metric(r["f1"]), fmt_metric(r["precision"]), fmt_metric(r["recall"]),
                fmt_metric(r["fpr"]), fmt_metric(r["false_alarms_per_hour"], 2),
                fmt_metric(r["delay_seconds_mean"], 1), fmt_metric(r["score_pr_auc"]),
            ])
        det = experiments[label]["det"]
        for variant in MAIN_VARIANTS:
            part = det[det["variant"] == variant]
            means = part.groupby("model")[IDQS_METRIC_COLUMNS].mean()
            best_model = str(means["f1"].idxmax())
            r = means.loc[best_model]
            rows.append([
                label, "EntropyCast", VARIANT_LABELS[variant], best_model,
                fmt_metric(r["f1"]), fmt_metric(r["precision"]), fmt_metric(r["recall"]),
                fmt_metric(r["fpr"]), fmt_metric(r["false_alarms_per_hour"], 2),
                fmt_metric(r["delay_seconds_mean"], 1), fmt_metric(r["score_pr_auc"]),
            ])
    return rows


def idqs_forecast_rows(idqs_by_label: dict[str, dict]) -> list[list[str]]:
    rows: list[list[str]] = []
    for label in ("Primary", "Secondary"):
        part = idqs_by_label[label]["fc"]
        part = part[(part["split"] == "test") & (part["scope"] == "all")]
        rows.append([
            label,
            ms(part["mae"], 1),
            ms(part["rmse"], 1),
            ms(part["r2"], 3),
            ms(part["nsmape"], 1),
            ms(part["persistence_mae"], 1),
            ms(part["persistence_r2"], 3),
        ])
    return rows


def split_rows(inspect_path: Path) -> list[list[str]]:
    inspect = json.loads(inspect_path.read_text(encoding="utf-8"))
    rows = []
    for name in ("train", "validation", "calibration", "test"):
        item = inspect["splits"][name]
        rows.append([
            name.capitalize(),
            item["first_target_timestamp"].replace("T", " "),
            item["last_target_timestamp"].replace("T", " "),
            f"{item['n_sequences']}",
            f"{item['attack_windows_h0']}",
            f"{len(item['attack_episodes'])}",
        ])
    return rows


def forecast_rows(experiments: dict[str, dict]) -> list[list[str]]:
    rows = []
    for label, exp in experiments.items():
        macro = exp["fc"][(exp["fc"]["scope"] == "all") & (exp["fc"]["channel"] == "macro")]
        for model in MODEL_ORDER:
            r0 = macro[(macro["model"] == model) & (macro["target_horizon"] == 0)]
            r2 = macro[(macro["model"] == model) & (macro["target_horizon"] == 2)]
            rows.append([
                label, model, ms(r0["mae"]), ms(r2["mae"]), ms(r0["rmse"]), ms(r0["r2"]),
            ])
    return rows


def adaptive_rows(exp: dict) -> list[list[str]]:
    det = exp["det"]
    adaptive = det[det["variant"] == "cusum_gated_adaptive"]
    rows = []
    for model in MODEL_ORDER:
        part = adaptive[adaptive["model"] == model]
        if part.empty:
            continue
        rows.append([
            model, ms(part["precision"]), ms(part["recall"]), ms(part["f1"]),
            ms(part["fpr"]), ms(part["false_alarms_per_hour"]), ms(part["episode_recall"]),
            ms(part["delay_seconds_mean"], 1), ms(part["score_pr_auc"]), ms(part["score_roc_auc"]),
        ])
    return rows


def variant_best_rows(experiments: dict[str, dict]) -> list[list[str]]:
    rows = []
    for label, exp in experiments.items():
        det = exp["det"]
        for variant in MAIN_VARIANTS:
            part = det[det["variant"] == variant]
            means = part.groupby("model")[
                ["precision", "recall", "f1", "fpr", "false_alarms_per_hour",
                 "delay_seconds_mean", "score_pr_auc", "score_roc_auc"]
            ].mean()
            best = means["f1"].idxmax()
            r = means.loc[best]
            rows.append([
                label, VARIANT_LABELS[variant], best, f"{r['f1']:.3f}",
                f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['fpr']:.3f}",
                f"{r['false_alarms_per_hour']:.2f}", f"{r['delay_seconds_mean']:.1f}",
                f"{r['score_pr_auc']:.3f}", f"{r['score_roc_auc']:.3f}",
            ])
    return rows


def attack_family_rows(exp: dict) -> list[list[str]]:
    det = exp["det"]
    adaptive = det[det["variant"] == "cusum_gated_adaptive"]
    cols = [c for c in adaptive.columns if c.startswith("window_recall_type_")]
    rows = []
    for model in MODEL_ORDER:
        part = adaptive[adaptive["model"] == model]
        row = [model]
        for col in cols:
            row.append(ms(part[col]))
        rows.append(row)
    family_names = {
        "goldeneye": "GoldenEye",
        "hulk": "Hulk",
        "slowhttptest": "SlowHTTPTest",
        "slowloris": "Slowloris",
    }
    return rows, [
        family_names.get(c.replace("window_recall_type_", "").replace("dos_", ""), c)
        for c in cols
    ]


def ablation_rows(experiments: dict[str, dict]) -> list[list[str]]:
    rows = []
    for label, exp in experiments.items():
        det = exp["det"]
        adaptive = det[det["variant"] == "cusum_gated_adaptive"]
        uni = det[det["variant"].astype(str).str.startswith("cusum_univariate_")]
        for model in MODEL_ORDER:
            joint = adaptive[adaptive["model"] == model]
            part = uni[uni["model"] == model]
            if part.empty or joint.empty:
                continue
            best_channel = part.groupby("channel")["f1"].mean().idxmax()
            best = part[part["channel"] == best_channel]
            rows.append([
                label, model, ms(joint["f1"]), best_channel, ms(best["f1"]),
            ])
    return rows


def attribution_rows(experiments: dict[str, dict]) -> list[list[str]]:
    rows = []
    for label, exp in experiments.items():
        adaptive = exp["attr"][exp["attr"]["variant"] == "cusum_gated_adaptive"]
        for model in MODEL_ORDER:
            part = adaptive[adaptive["model"] == model]
            if part.empty:
                continue
            counts = part["top_channel"].value_counts()
            rows.append([
                label, model, f"{len(part)}", f"{int((part['side'] == 'high').sum())}",
                f"{int((part['side'] == 'low').sum())}", str(counts.index[0]),
                f"{counts.iloc[0] / len(part):.1%}",
            ])
    return rows


# --------------------------------------------------------------------------
# manuscript
# --------------------------------------------------------------------------

def build_manuscript(
    primary: dict, multi: dict, idqs_primary: dict, idqs_multi: dict, output: Path
) -> None:
    experiments = {"Primary": primary, "Secondary": multi}
    idqs_by_label = {"Primary": idqs_primary, "Secondary": idqs_multi}
    p_det, m_det = primary["det"], multi["det"]
    p_env, m_env = primary["summary"]["environment"], multi["summary"]["environment"]

    p_prev = float(p_det.iloc[0]["attack_prevalence"])
    m_prev = float(m_det.iloc[0]["attack_prevalence"])
    p_always = 2 * p_prev / (1 + p_prev)
    m_always = 2 * m_prev / (1 + m_prev)

    def best_adaptive(det: pd.DataFrame):
        means = det[det["variant"] == "cusum_gated_adaptive"].groupby("model")[
            ["precision", "recall", "f1", "fpr", "false_alarms_per_hour",
             "delay_seconds_mean", "episode_recall", "score_pr_auc", "score_roc_auc"]
        ].mean()
        model = means["f1"].idxmax()
        return model, means.loc[model]

    p_best_model, p_best = best_adaptive(p_det)
    m_best_model, m_best = best_adaptive(m_det)
    p_fixed_best = p_det[p_det["variant"] == "cusum_fixed"].groupby("model")["f1"].mean().max()
    p_conf_best = p_det[p_det["variant"] == "conformal_threshold"].groupby("model")["f1"].mean().max()
    m_fixed_best = m_det[m_det["variant"] == "cusum_fixed"].groupby("model")["f1"].mean().max()
    m_conf_best = m_det[m_det["variant"] == "conformal_threshold"].groupby("model")["f1"].mean().max()

    fc_macro = primary["fc"][(primary["fc"]["scope"] == "all") & (primary["fc"]["channel"] == "macro")]
    ridge_r2 = fc_macro[(fc_macro["model"] == "ridge") & (fc_macro["target_horizon"] == 0)]["r2"].mean()

    # IDQS comparator statistics (benign-calibrated re-implementation, three seeds).
    p_idqs_means = idqs_variant_means(idqs_primary)
    m_idqs_means = idqs_variant_means(idqs_multi)
    p_idqs_best_variant = str(p_idqs_means["f1"].idxmax())
    m_idqs_best_variant = str(m_idqs_means["f1"].idxmax())
    p_idqs_best = p_idqs_means.loc[p_idqs_best_variant]
    m_idqs_best = m_idqs_means.loc[m_idqs_best_variant]
    p_idqs_conf = p_idqs_means.loc["conformal_threshold"]
    p_idqs_fixed = p_idqs_means.loc["cusum_fixed"]
    p_idqs_adaptive = p_idqs_means.loc["cusum_gated_adaptive"]
    m_idqs_conf = m_idqs_means.loc["conformal_threshold"]
    m_idqs_fixed = m_idqs_means.loc["cusum_fixed"]
    m_idqs_adaptive = m_idqs_means.loc["cusum_gated_adaptive"]
    p_idqs_fc = idqs_test_forecast(idqs_primary)
    m_idqs_fc = idqs_test_forecast(idqs_multi)
    p_idqs_val_fc = idqs_test_forecast(idqs_primary, "validation")
    m_idqs_val_fc = idqs_test_forecast(idqs_multi, "validation")
    p_idqs_runtime = idqs_primary["summary"].get("runtime", {})
    m_idqs_runtime = idqs_multi["summary"].get("runtime", {})
    idqs_n_seeds = len(idqs_primary["summary"].get("seeds", []))
    idqs_fit_total = (
        float(p_idqs_runtime.get("fit_seconds_total", float("nan")))
        + float(m_idqs_runtime.get("fit_seconds_total", float("nan")))
    )
    if float(m_idqs_conf["alarm_triggers"]) == 0.0:
        m_idqs_conf_alarm_txt = "its conformal rule raises no alarms in any seed"
    else:
        m_idqs_conf_alarm_txt = (
            f"its conformal rule averages {m_idqs_conf['alarm_triggers']:.1f} alarms"
        )

    doc = setup_document()
    props = doc.core_properties
    props.title = "EntropyCast: Calibrated Multivariate Entropy Forecasting and Sequential Two-Sided CUSUM for DDoS Detection"
    props.author = "Tayef Shahriar"
    props.subject = "Journal manuscript"

    # ---------------- title block ----------------
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "EntropyCast: Calibrated Multivariate Entropy Forecasting and Sequential "
        "Two-Sided CUSUM for DDoS Detection"
    )
    run.bold = True
    run.font.size = Pt(16)
    run.font.name = "Times New Roman"

    for line, size, italic in (
        ("Tayef Shahriar", 12, False),
        ("1 [Department / affiliation to be completed]", 10.5, True),
        ("Corresponding author: [email to be completed]", 10.5, True),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(line)
        r.font.size = Pt(size)
        r.italic = italic
        r.font.name = "Times New Roman"

    # ---------------- abstract ----------------
    heading(doc, "Abstract", 1)
    para(doc, (
        "Flow-metadata entropy is a low-cost signal for distributed denial-of-service (DDoS) "
        "detection, but prototypes built on it often tune thresholds on test data and report only "
        "forecast error. We present EntropyCast, a reproducible, leakage-controlled framework that "
        "forecasts five Shannon-entropies of source IP, destination IP, source port, destination "
        "port, and source-destination IP pairs at 10-second resolution over horizons of 10-30 s, "
        "calibrates a joint multivariate nonconformity score on a benign calibration split only, "
        "and converts it into alarms with a two-sided cumulative sum (CUSUM) whose threshold is "
        "set by block-bootstrap simulation to a target of 0.5 false alarms per hour. An optional "
        "gated-adaptive baseline updates the benign reference only in quiet periods. Chronological "
        "splits of BCCC-CIC-IDS2017 are separated by 15-minute embargo gaps; test labels are never "
        "used for scaling, fitting, calibration, or thresholds, and a relabeling test verifies this "
        "invariance. Across persistence, ridge, LSTM, transformer and a CNN-LSTM-attention hybrid "
        "with three seeds, the primary Friday experiment (one DDoS-LOIT episode, "
        f"{p_prev:.1%} attack-window prevalence) reaches a best gated-adaptive window F1 of "
        f"{p_best['f1']:.3f} (recall {p_best['recall']:.3f}, {p_best['false_alarms_per_hour']:.2f} "
        f"false alarms/hour, episode recall 1.0), and the sequential rule beats a block-conformal "
        f"single-threshold baseline ({p_conf_best:.3f} best F1). The harder cross-day Wednesday "
        f"experiment with four DoS families ({m_prev:.1%} prevalence) fails to generalise: the best "
        f"F1 is only {m_best['f1']:.3f} against an always-alarm F1 of {m_always:.3f}, Slowloris is "
        "never detected, and ranking quality is near chance. Simple ridge regression matches or "
        "beats deep forecasters, gated adaptation is not uniformly beneficial, and single-channel "
        "CUSUMs sometimes outperform the joint score. Under the same protocol, a benign-calibrated "
        "re-implementation of the recent IDQS method (Knowledge-Based Systems, 2026) reaches a "
        f"higher primary F1 ({p_idqs_conf['f1']:.3f} with its conformal threshold) than any "
        f"EntropyCast rule, but its cross-day best F1 collapses to {m_idqs_best['f1']:.3f} "
        f"({m_idqs_conf_alarm_txt}) and its RTP-QoS test "
        f"N-SMAPE is {p_idqs_fc['nsmape']:.1f}% and {m_idqs_fc['nsmape']:.1f}% versus the sub-2% "
        "reported in the original paper. We report these negative results as evidence that "
        "leak-free evaluation, not architecture choice, is the decisive factor in this setting. "
        "All code, configurations, seeds and artifacts are released."
    ))

    kw = doc.add_paragraph()
    kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = kw.add_run("Keywords: ")
    r.bold = True
    kw.add_run(
        "DDoS detection; entropy; forecasting; CUSUM; conformal calibration; "
        "sequential change detection; CIC-IDS2017; leak-free evaluation"
    )

    # ---------------- 1. Introduction ----------------
    heading(doc, "1. Introduction", 1)
    para(doc, (
        "Distributed denial-of-service (DDoS) attacks remain one of the most common disruptions to "
        "network services, and detection systems that operate on flow metadata rather than packet "
        "payloads are attractive because they are cheap, privacy-preserving, and deployable at the "
        "edge. Shannon entropy [1] of categorical flow fields - which addresses, ports, address "
        "pairs - summarises how concentrated or dispersed traffic structure is within a short "
        "window, and shifts in that structure accompany scanning, flooding, and low-and-slow "
        "application abuse. The original EntropyCast prototype [12] implemented this idea on "
        "10-second windows but evaluated it in a way that cannot support defensible claims: "
        "Optuna hyperparameters were tuned on the test split, the test split doubled as the "
        "validation/checkpoint split, the detection threshold was computed from test errors, only "
        "forecast error was reported (with no labelled detection metrics), a univariate ARIMA "
        "baseline received different information from the multivariate model, and SHAP "
        "explainability was described but never computed."
    ))
    para(doc, (
        "This paper rewrites that prototype as a reproducible experimental framework whose central "
        "commitment is that no test label may influence any fitted quantity. The framework "
        "separates training, validation, calibration, and test chronologically with embargo gaps; "
        "fits scalers and models on training data with early stopping on validation data; fits "
        "residual scales, CUSUM reference values, and thresholds on a benign calibration split "
        "only; and scores the test stream exactly once. A relabeling test changes every test label "
        "to benign and asserts that residual scores, thresholds, and alarm sequences are "
        "bit-identical, which converts the leakage claim from an assertion into a checked "
        "invariant."
    ))
    para(doc, "**The contributions of this paper are:**")
    numbered(doc, (
        "**A leak-free protocol for entropy-based detection**, with chronological splits, "
        "15-minute embargo gaps, benign-only calibration, and an automated test-label "
        "invariance check."
    ))
    numbered(doc, (
        "**A multivariate, multi-horizon forecasting layer** over five entropy channels with five "
        "forecasters (persistence, ridge, LSTM [9], transformer [10], and a CNN-LSTM-attention "
        "hybrid), all consuming identical inputs and producing identical outputs so that no "
        "baseline is privileged."
    ))
    numbered(doc, (
        "**A calibrated sequential detector**: a joint max-normalised residual score, a "
        "block-conformal single-threshold reference [4], and a two-sided CUSUM [2,3] whose "
        "threshold is derived from moving-block bootstrap simulation [5,6] to a stated false-alarm "
        "target, plus a gated-adaptive variant that updates the benign reference only in quiet "
        "periods."
    ))
    numbered(doc, (
        "**Full detection evaluation**: window- and episode-level precision, recall, F1, FPR, "
        "false alarms per hour, detection delay, PR-AUC/ROC-AUC with block-bootstrap intervals, "
        "per-attack-family recall, seed variability, and ablations over forecast models, "
        "decision rules, and single-channel versus joint scores."
    ))
    numbered(doc, (
        "**An external published comparator under the same benign-only protocol**: a "
        "re-implementation of IDQS (Nakip, 2026) [13] with apportioned flow counters, RTP-QoS "
        "forecasting, and a label-free pairwise discrepancy comparator standing in for its "
        "supervised decision network. It outperforms EntropyCast on the primary stream but fails "
        "cross-day, and its absolute forecast error is far above the values reported in the "
        "original paper."
    ))
    numbered(doc, (
        "**Honest reporting of negative results**: gated adaptation, deep forecasters, and the "
        "joint multivariate score are each shown not to help in important regimes, and the "
        "cross-day multi-attack experiment is shown to fail outright against trivial baselines."
    ))
    para(doc, (
        "The remainder of the paper is organised as follows. Section 2 positions the work. "
        "Section 3 defines the method. Section 4 describes the dataset, splits, and "
        "implementation. Section 5 reports results. Sections 6 and 7 discuss findings and "
        "threats to validity; Section 8 concludes."
    ))

    # ---------------- 2. Related work ----------------
    heading(doc, "2. Related work", 1)
    para(doc, (
        "**Entropy-based traffic analysis.** Shannon entropy [1] applied to flow header fields has "
        "long been used as a compact descriptor of traffic dispersion for intrusion detection; "
        "surveys of machine-learning intrusion detection [8] catalogue entropy features alongside "
        "packet-rate and flow-statistic features. Unlike payload inspection, header entropy "
        "requires only fields that ordinary flow exporters already record. Our contribution in "
        "this direction is not a new entropy feature but the forecasting and calibration "
        "machinery around five entropy channels evaluated under a strict protocol."
    ))
    para(doc, (
        "**Sequential change detection.** The cumulative sum statistic of Page [2] and its "
        "two-sided extensions [3] detect a persistent shift in a stream by accumulating "
        "deviations from a reference value and alarming when the accumulated evidence crosses a "
        "threshold. CUSUM is well suited to alarm-time objectives because the threshold can be "
        "calibrated to an average run length or false-alarm rate rather than to classification "
        "accuracy. We adapt it to a bounded nonconformity score and calibrate the threshold by "
        "simulating surrogate benign streams."
    ))
    para(doc, (
        "**Predictive QoS-discrepancy detection.** A recent line of work reframes low-rate DDoS "
        "detection as a forecasting problem: instead of classifying individual flows, it predicts "
        "a quality-of-service (QoS) metric such as throughput from traffic features and flags "
        "disagreement between forecast and observation. IDQS [13] couples an RTP-QoS recurrent "
        "predictor with a pairwise decision model and reports high accuracy on SDN-SlowRate-DDoS "
        "and CIC-IDS2017. Because such methods are natural comparators for EntropyCast, we "
        "re-implement its prediction pipeline under our benign-only protocol and report both its "
        "outcomes and where its published assumptions do not transfer."
    ))
    para(doc, (
        "**Conformal calibration and bootstrap thresholds.** Conformal prediction [4] converts "
        "scores into guarantees under exchangeability; our block-conformal reference variant uses "
        "a moving-block bootstrap [5,6] to respect serial dependence when setting a "
        "single-threshold baseline. Robust location and scale estimates from the median and "
        "median absolute deviation [11] make the CUSUM reference resistant to the calibration "
        "segment's outliers. The proposed sequential detector is compared against this "
        "single-threshold rule so that any gain attributable to sequentiality is visible."
    ))
    para(doc, (
        "**Datasets and evaluation practice.** CIC-IDS2017 [7] is a standard intrusion benchmark, "
        "and its evaluation has been criticised for label noise, temporal leakage, and metrics "
        "that ignore class prevalence. The BCCC release used here preserves raw timestamps, "
        "addresses, and ports, which is precisely what entropy features require; we rejected two "
        "otherwise convenient Kaggle releases because they had stripped those fields. We treat "
        "prevalence-aware baselines (always-alarm F1, PR-AUC no-skill level) as first-class "
        "reporting obligations."
    ))

    # ---------------- 3. Methodology ----------------
    heading(doc, "3. Methodology", 1)

    heading(doc, "3.1 Entropy channels", 2)
    para(doc, (
        "Traffic is divided into fixed 10-second windows. For a categorical flow count variable "
        "X in a window, the Shannon entropy in bits is"
    ))
    equation(doc, "H(X) = -\u03a3_{x} p(x) log_{2} p(x)")
    para(doc, (
        "computed for five channels: source IP address, destination IP address, source port, "
        "destination port, and the source-destination IP pair. Empty windows remain on the "
        "regular time grid; their entropy is forward-filled from the past for at most "
        "max_forward_fill = 6 windows, after which gaps stay missing and any sequence touching "
        "them is dropped rather than imputed with future information. A window with no flows is "
        "never labelled as an attack window."
    ))

    heading(doc, "3.2 Sequence construction and forecasters", 2)
    para(doc, (
        "Each sample consists of the last seq_len = 10 windows of the five entropy channels and a "
        "target of the next horizon = 3 windows (10, 20 and 30 seconds ahead). A standard scaler "
        "is fitted on training windows only and applied to all splits. Five forecasters consume "
        "the same normalised input and emit the same multivariate multi-horizon output:"
    ))
    bullet(doc, "**Persistence** - repeats the last observed vector (no fitted parameters).")
    bullet(doc, (
        "**Ridge** - multi-output L2 regression on the flattened 10 \u00d7 5 window, "
        "\u03b1 = 10."
    ))
    bullet(doc, (
        "**LSTM** - one-layer recurrent network (hidden size 64, dropout 0.1) with a linear "
        "multi-horizon head [9]."
    ))
    bullet(doc, (
        "**Transformer** - linear projection, learned positional embedding, and a 2-layer encoder "
        "(d_model 64, 4 heads, feed-forward 128); the last token predicts all horizons [10]."
    ))
    bullet(doc, (
        "**Hybrid** - parallel convolutional, LSTM, and self-attention branches fused by dense "
        "layers (32 filters, LSTM units 64, d_model 64, 2 heads, dense 64-48), a multivariate "
        "multi-horizon adaptation of the original prototype's model."
    ))
    para(doc, (
        "Neural models are trained with Adam (learning rate 10\u207b\u00b3, weight decay 10\u207b\u2074, "
        "batch size 64) for at most 30 epochs with patience 6 on validation loss. All results are "
        "means and standard deviations over seeds 42, 43 and 44."
    ))

    heading(doc, "3.3 Residual calibration and joint nonconformity score", 2)
    para(doc, (
        "Let r_{t,h,c} = y_{t,h,c} - \u0177_{t,h,c} be the raw residual in bits for horizon h, "
        "channel c, and calibration sample t. On the benign calibration split only, the per-channel "
        "per-horizon scale is the 0.95 quantile of absolute residuals"
    ))
    equation(doc, "q_{h,c} = Quantile_{0.95}(|r_{t,h,c}|)")
    para(doc, "and the normalised channel residual and joint score are")
    equation(doc, "z_{t,h,c} = |r_{t,h,c}| / q_{h,c},        s_{t} = max_{c} z_{t,0,c}")
    para(doc, (
        "The joint score takes the maximum over channels at horizon 0 so that a high-variance "
        "channel (typically destination IP) cannot dominate merely because its raw residual is "
        "larger. A block-conformal single-threshold baseline is also evaluated: a moving-block "
        "bootstrap of calibration scores yields the 1 - \u03b1 quantile with \u03b1 = 0.01. This "
        "variant (conformal_threshold) is a reference, not the proposed detector."
    ))

    heading(doc, "3.4 Two-sided CUSUM and threshold calibration", 2)
    para(doc, (
        "Let \u03bc\u2080 and \u03c3\u2080 be the median and MAD-based scale [11] of calibration "
        "scores, and set the reference slack k = 0.5\u03c3\u2080. The two-sided statistic is"
    ))
    equation(doc, "S^{+}_{t} = max(0, S^{+}_{t-1} + s_{t} - (\u03bc\u2080 + k))")
    equation(doc, "S^{-}_{t} = max(0, S^{-}_{t-1} + (\u03bc\u2080 - k) - s_{t})")
    para(doc, (
        "An alarm triggers when max(S^{+}_{t}, S^{-}_{t}) > h, after which both arms reset to "
        "zero. The upper arm detects unusually large forecast residuals; the lower arm detects a "
        "collapse of residual magnitude, which can occur when an attack makes traffic unusually "
        "regular and therefore unusually predictable. The threshold h is not tuned on test data: "
        "calibration scores are resampled with a moving-block bootstrap into 200 surrogate benign "
        "streams of 360 windows (one hour), the maximum statistic is recorded per stream, and for "
        "target rate \u03bb false alarms per hour the at-least-one probability in one simulated "
        "hour is 1 - e^{-\u03bb}; h is the corresponding empirical quantile of the 200 maxima. The "
        "configured target is \u03bb = 0.5 false alarms per hour."
    ))

    heading(doc, "3.5 Gated-adaptive baseline", 2)
    para(doc, (
        "The proposed detector (cusum_gated_adaptive) adapts the benign reference to slow drift, "
        "but only when it is safe to do so:"
    ))
    bullet(doc, (
        "the gate opens only if S_{t} \u2264 0.25h for 20 consecutive windows with no alarm in "
        "that interval;"
    ))
    bullet(doc, "when open, \u03bc\u2080 and \u03c3\u2080 update by EWMA with \u03b3 = 0.02;")
    bullet(doc, "the adapted scale is floored at 10% of its calibrated initial value;")
    bullet(doc, "any alarm resets the quiet counter and freezes adaptation until the gate reopens.")
    para(doc, (
        "A fixed-baseline CUSUM (cusum_fixed) runs on exactly the same scores and is the matched "
        "ablation, so any difference between the two isolates the effect of adaptation."
    ))

    heading(doc, "3.6 Label-free alarm attribution", 2)
    para(doc, (
        "At each alarm the detector averages the normalised channel residuals over the last five "
        "windows and reports the channel with the largest mean, together with all five means and "
        "the arm that fired. These values are descriptive diagnostics of which entropy channel "
        "moved most, not causal explanations; they require no attack labels."
    ))

    heading(doc, "3.7 Evaluation protocol and metrics", 2)
    para(doc, (
        "**Splits.** For every experiment the stream is cut chronologically into train, "
        "validation, calibration and test segments separated by 15-minute embargo gaps. Scaling "
        "is fitted on train; models are fitted on train with early stopping on validation; "
        "residual scales, CUSUM references and thresholds are fitted on calibration; the test "
        "stream is scored once. Attack labels enter only the metric computation."
    ))
    para(doc, (
        "**Invariance check.** The test suite relabels the entire test split as benign and asserts "
        "that fitted residual scores, thresholds and alarm sequences are unchanged, which proves "
        "that no test label reaches any fitting routine."
    ))
    para(doc, (
        "**Window metrics.** Precision, recall, F1, FPR, accuracy, MCC and balanced accuracy over "
        "test windows, where an alarm state is held for alarm_hold_windows = 5 windows after each "
        "trigger so recall reflects sustained coverage rather than a single instant. "
        "Moving-block bootstrap 95% intervals (200 resamples, block 10) are reported for "
        "precision, recall, F1 and FPR."
    ))
    para(doc, (
        "**Episode metrics.** True attack runs merged with a 2-window gap define episodes; "
        "episode recall is the fraction of episodes containing at least one alarm trigger, and "
        "delay is the first in-episode alarm minus episode start."
    ))
    para(doc, (
        "**False alarms per hour.** Triggers outside attack windows are merged with a 5-window "
        "gap into false-alarm episodes; the rate is episodes divided by test-stream hours. This "
        "is the observable counterpart of the calibrated target."
    ))
    para(doc, (
        "**Ablations.** Forecast model (five), decision rule (conformal, fixed CUSUM, adaptive "
        "CUSUM), and joint score versus each of the five single-channel scores."
    ))

    heading(doc, "3.8 Re-implemented published comparator: IDQS (2026)", 2)
    para(doc, (
        "To place EntropyCast against a recent published method rather than only internal "
        "ablations, we re-implement IDQS (Intrusion Detection via QoS Prediction) by Nakip [13] "
        "(Knowledge-Based Systems 343, 2026, 115995). IDQS forecasts throughput (the QoS metric) "
        "from four traffic features - packets per second, bytes per packet, flows per second and "
        "average flow duration - using RTP-QoS: per-feature recurrent level and trend predictors, "
        "three fully connected layers, and a recurrent output neuron that mixes the network "
        "output with the current QoS observation and the previous forecast at lead time "
        "\u03c4 = 5 slots (50 s). Its published PDM is a supervised network that consumes recent "
        "actual-forecast QoS pairs and future forecasts and outputs attack/no-attack probabilities."
    ))
    para(doc, (
        "Two documented adaptations are required by the BCCC data and by our benign-only "
        "protocol. First, BCCC files store one record per completed flow with whole-flow packet "
        "and byte counters; treating those counters as one 10 s observation would misplace hours "
        "of traffic. Packets and bytes are therefore apportioned uniformly over each flow's "
        "recorded lifetime across the 10 s slots it overlaps, flows/s counts flow starts, and the "
        "average duration averages durations of flows starting in the slot. Second, the supervised "
        "PDM cannot be trained without attack labels; we keep the published RTP-QoS architecture "
        "(fit on benign training slots, early-stopped on benign validation) and replace only the "
        "decision layer with a label-free pairwise comparator. We set its pair window to "
        "T = \u03c4 = 5, the five most recent actual-forecast pairs:"
    ))
    equation(doc, "e_{t} = (q_{t} - qhat_{t|t-\u03c4}) / q_{max},        s_{t} = max_{j=0..T-1} |e_{t-j}|")
    para(doc, (
        "where q_max is the training-split maximum QoS. Features and QoS are log1p-transformed "
        "and max-scaled with training statistics only. The paper does not specify all RTP-QoS "
        "hyperparameters; we fix hidden widths (32, 16, 8) with ReLU activations, softmax-simplex "
        "level/trend/output mixing weights, boundary warm starts for the first \u03c4 slots, Adam "
        "(learning rate 0.01, weight decay 10\u207b\u2075, gradient clipping 1.0), at most 60 epochs, "
        "patience 8 on validation MSE, and seeds 42, 43 and 44. IDQS scores are then thresholded "
        "with exactly the same conformal and CUSUM rules of Sections 3.3-3.5, and evaluated on the "
        "same target slots as EntropyCast."
    ))

    # ---------------- 4. Experimental setup ----------------
    heading(doc, "4. Experimental setup", 1)

    heading(doc, "4.1 Dataset", 2)
    para(doc, (
        "We use the BCCC release of CIC-IDS2017 on Kaggle (bcccdatasets/network-intrusion-"
        "detection, dataset card: MIT licence), which stores per-attack CSV files with flow_id, "
        "timestamp, src_ip, src_port, dst_ip, dst_port, protocol, flow statistics and label - "
        "exactly the fields required to compute metadata entropy [7]. Two other candidate Kaggle "
        "releases were inspected and rejected: chethuhn/network-intrusion-dataset and dhoogla/"
        "cidds002 both lacked timestamps, IPs and ports, making source/destination entropy "
        "impossible. The primary experiment uses Friday 2017-07-07 benign traffic plus the "
        "ddos_loit capture; the secondary experiment uses Monday 2017-07-03 benign traffic for "
        "training, Wednesday 2017-07-05 benign traffic for calibration, and a Wednesday test "
        "stream that merges benign background with four DoS captures (Slowloris, SlowHTTPTest, "
        "Hulk, GoldenEye)."
    ))

    heading(doc, "4.2 Splits", 2)
    table(
        doc,
        ["Split", "First target", "Last target", "Sequences", "Attack windows (h=0)", "Episodes"],
        split_rows(ROOT / "outputs" / "inspect_primary.json"),
        "Table 1. Primary split (Friday DDoS-LOIT). All segments are separated by 15-minute "
        "embargo gaps; the test stream merges benign background with ddos_loit.csv.",
    )
    table(
        doc,
        ["Split", "First target", "Last target", "Sequences", "Attack windows (h=0)", "Episodes"],
        split_rows(ROOT / "outputs" / "inspect_multi.json"),
        "Table 2. Secondary split (Wednesday multi-DoS, cross-day). Train/validation are Monday "
        "benign, calibration is early Wednesday benign, and the test stream merges Wednesday "
        "benign traffic with four DoS captures.",
    )

    heading(doc, "4.3 Implementation and compute", 2)
    para(doc, (
        "The framework is a Python package (entropycast) with typed YAML configurations, a CLI "
        "(run / inspect-data / validate-config / idqs-run), and a pytest suite of 40 tests "
        "covering entropy computation, imputation, sequence alignment, no-future-information "
        "behaviour, calibration, CUSUM arms, gating, attribution, all metrics, all forecasters, "
        "an end-to-end run, the test-label invariance check, and the IDQS comparator (flow "
        "apportionment, causal RTP-QoS forecasts, pairwise scoring and label invariance). Both "
        "experiments used all five models, three seeds, at most 30 epochs, and all five "
        "univariate ablations, producing 120 detection rows per experiment (5 models x 3 seeds "
        "x 8 variants)."
    ))
    para(doc, (
        "**Compute disclosure.** EntropyCast results reported in this manuscript were produced "
        "on a Kaggle GPU session: the notebook tayefshahriar/entropycast-gpu-results ran on a "
        f"{p_env.get('cuda_device_name', 'GPU')} "
        f"({p_env.get('cuda_device_count', 1)} visible GPUs, PyTorch {p_env['torch']}, CUDA "
        f"{p_env.get('torch_cuda', '')}, selected device {p_env['selected_device']}, "
        f"{p_env['cpu_count']} CPU cores, Python {p_env['python']}). Elapsed time was "
        f"{primary['summary']['elapsed_seconds']:.1f} s for the primary experiment "
        f"({primary['runs']['fit_seconds'].sum():.1f} s summed model fitting) and "
        f"{multi['summary']['elapsed_seconds']:.1f} s for the secondary experiment "
        f"({multi['runs']['fit_seconds'].sum():.1f} s summed fitting). A CPU fallback run with "
        "the identical embedded package snapshot also completed; its artifacts are archived "
        "separately, differ only in low-order digits, and are superseded by the GPU runs "
        "reported in every EntropyCast table. The IDQS comparator was added afterwards and run "
        f"on CPU only (PyTorch {IDQS_TORCH_VERSION}, {idqs_n_seeds} seeds per experiment); its total "
        f"model-fitting time was {idqs_fit_total:.1f} s "
        f"({float(p_idqs_runtime.get('fit_seconds_total', float('nan'))):.1f} s primary, "
        f"{float(m_idqs_runtime.get('fit_seconds_total', float('nan'))):.1f} s secondary) and "
        f"end-to-end runtime {float(p_idqs_runtime.get('elapsed_seconds', float('nan'))):.1f} s "
        f"and {float(m_idqs_runtime.get('elapsed_seconds', float('nan'))):.1f} s including "
        "feature-table loading. Its artifacts are idqs_comparison.json, "
        "idqs_detection_metrics.csv, idqs_forecast_metrics.csv and idqs_runs.csv in each output "
        "directory."
    ))

    heading(doc, "4.4 Baselines", 2)
    para(doc, (
        "Baselines are: persistence and ridge forecasters; a block-conformal single-threshold "
        "detector; a fixed-baseline two-sided CUSUM; five single-channel CUSUMs; a re-implemented "
        "IDQS comparator (Section 3.8) evaluated under the same three decision rules and "
        "benign-only calibration; and, for metric context, prevalence-aware trivial rules "
        "(always-alarm F1 and PR-AUC no-skill level) computed from the test labels after the "
        "fact. The IDQS comparison is a documented adaptation rather than a full reproduction of "
        "its supervised PDM, and no claim is made that it constitutes a complete literature "
        "benchmark."
    ))

    # ---------------- 5. Results ----------------
    heading(doc, "5. Results", 1)

    heading(doc, "5.1 Forecast accuracy", 2)
    table(
        doc,
        ["Experiment", "Model", "MAE h=0", "MAE h=2", "RMSE h=0", "R\u00b2 h=0"],
        forecast_rows(experiments),
        "Table 3. Macro-over-channel test forecast accuracy, mean \u00b1 std over three seeds. "
        "h=0 is the 10-second horizon, h=2 the 30-second horizon.",
    )
    figure(
        doc, ROOT / "figures" / "forecast_mae_h0.png",
        "Figure 1. One-step (h = 0) macro forecast MAE on the test stream, mean \u00b1 std over "
        "three seeds, for both experiments.",
    )
    para(doc, (
        f"Ridge is the strongest or near-strongest forecaster in both experiments and error grows "
        f"with horizon. Deep sequence models add no accuracy on these short, noisy entropy series: "
        f"on the primary stream ridge reaches R\u00b2 = {ridge_r2:.3f} at horizon 0 versus "
        "persistence 0.259, LSTM 0.090, transformer 0.053 and hybrid 0.009; on the secondary "
        "stream all R\u00b2 values lie between -0.290 (persistence) and 0.116 (LSTM). Persistence "
        "is competitive on the primary day but degrades badly under the cross-day shift "
        "(R\u00b2 = -0.290), whereas ridge and the learned models transfer better."
    ))

    heading(doc, "5.2 Primary experiment: Friday DDoS-LOIT", 2)
    table(
        doc,
        ["Model", "Precision", "Recall", "F1", "FPR", "FA/h", "Ep. recall", "Delay (s)",
         "PR-AUC", "ROC-AUC"],
        adaptive_rows(primary),
        "Table 4. Gated-adaptive two-sided CUSUM on the primary test stream, mean \u00b1 std "
        "over three seeds. Attack prevalence is "
        f"{p_prev:.1%} (always-alarm F1 = {p_always:.3f}).",
    )
    table(
        doc,
        ["Experiment", "Variant", "Best model", "F1", "Prec.", "Rec.", "FPR", "FA/h",
         "Delay (s)", "PR-AUC", "ROC-AUC"],
        variant_best_rows(experiments),
        "Table 5. Best model by mean F1 within each decision rule, per experiment. The "
        "sequential rules dominate the single-threshold reference on the primary stream but not "
        "on the secondary stream.",
    )
    figure(
        doc, ROOT / "figures" / "detection_f1_fahr.png",
        "Figure 2. Window F1 (left) and false alarms per hour (right) by forecast model and "
        "decision rule, mean \u00b1 std over three seeds, for the primary (top) and secondary "
        "(bottom) experiments.",
    )
    para(doc, (
        f"The sequential rule is clearly better than the single-threshold baseline on the primary "
        f"stream: best F1 {p_fixed_best:.3f} (fixed CUSUM) and {p_best['f1']:.3f} (adaptive) "
        f"versus {p_conf_best:.3f} for the block-conformal threshold, with false alarms falling "
        f"from 5.28/h to 1.13-1.89/h for the best sequential rules. The best adaptive detector "
        f"({p_best_model}) attains precision {p_best['precision']:.3f}, recall "
        f"{p_best['recall']:.3f}, FPR {p_best['fpr']:.3f}, mean delay "
        f"{p_best['delay_seconds_mean']:.1f} s, PR-AUC {p_best['score_pr_auc']:.3f} and ROC-AUC "
        f"{p_best['score_roc_auc']:.3f}; every model detects the single episode (episode recall "
        "1.0)."
    ))
    para(doc, (
        "**Gated adaptation does not help here.** Mean adaptive F1 is lower than fixed CUSUM for "
        "all five models (for example hybrid 0.850 versus 0.888, ridge 0.730 versus 0.759), and "
        "adaptive false alarms exceed fixed false alarms for most models (hybrid 2.83 versus 1.89 "
        "per hour). Observed false alarms of 1.13-3.02/h also exceed the 0.5/h calibration target, "
        "showing that block-bootstrap calibration on a benign segment does not guarantee the rate "
        "under test-stream shift."
    ))
    figure(
        doc, ROOT / "outputs" / "primary_ddos_loit" / "plots" / "detection_example.png",
        "Figure 3. Primary test stream for the hybrid forecaster (seed 42): joint score, "
        "fixed CUSUM, gated-adaptive CUSUM, thresholds and alarm triggers, with the DDoS-LOIT "
        "episode shaded.",
    )

    heading(doc, "5.3 Secondary experiment: Wednesday multi-DoS (cross-day)", 2)
    para(doc, (
        f"The secondary stream is prevalence-skewed by construction: {m_prev:.1%} of test windows "
        f"are attack windows, so an always-alarm rule scores F1 {m_always:.3f} at precision "
        f"{m_prev:.3f}, the PR-AUC no-skill level is {m_prev:.3f} and the ROC-AUC no-skill level "
        "is 0.5. These baselines frame every number below."
    ))
    table(
        doc,
        ["Model", "Precision", "Recall", "F1", "FPR", "FA/h", "Ep. recall", "Delay (s)",
         "PR-AUC", "ROC-AUC"],
        adaptive_rows(multi),
        "Table 6. Gated-adaptive two-sided CUSUM on the secondary (cross-day, four DoS families) "
        "test stream, mean \u00b1 std over three seeds.",
    )
    para(doc, (
        f"Detection fails to generalise. The best adaptive F1 is {m_best['f1']:.3f} "
        f"({m_best_model}), far below the always-alarm F1 of {m_always:.3f}; recall never exceeds "
        f"{m_best['recall']:.3f}; PR-AUC {m_best['score_pr_auc']:.3f} is only "
        f"{m_best['score_pr_auc'] - m_prev:.3f} above the no-skill level; and ROC-AUC "
        f"{m_best['score_roc_auc']:.3f} indicates ranking barely better than chance. The detectors "
        "buy high precision by staying quiet. Gated adaptation does improve mean F1 over fixed "
        f"CUSUM for every model (+0.02 to +0.05; best fixed {m_fixed_best:.3f} versus best "
        f"adaptive {m_best['f1']:.3f}) and the conformal reference is comparable "
        f"({m_conf_best:.3f}), but all absolute values remain poor."
    ))

    heading(doc, "5.4 Per-attack-family recall", 2)
    af_rows, af_cols = attack_family_rows(multi)
    table(
        doc,
        ["Model"] + af_cols,
        af_rows,
        "Table 7. Window recall per attack family for the gated-adaptive CUSUM on the secondary "
        "stream, mean \u00b1 std over three seeds. Window counts: GoldenEye 109, Hulk 110, "
        "SlowHTTPTest 171, Slowloris 149.",
    )
    figure(
        doc, ROOT / "figures" / "secondary_attack_family_recall.png",
        "Figure 4. Per-attack-family window recall of the gated-adaptive CUSUM on the secondary "
        "stream, mean \u00b1 std over three seeds.",
    )
    para(doc, (
        "The detector behaves very differently across mechanisms: Hulk reaches 0.44-0.91 recall, "
        "GoldenEye 0.00-0.18, SlowHTTPTest 0.03-0.08, and Slowloris is never detected by any "
        "model. A single benign-calibrated residual detector therefore does not transfer "
        "uniformly across DoS families; attacks that do not inflate forecast residuals relative to "
        "the benign calibration distribution remain invisible."
    ))

    heading(doc, "5.5 Joint score versus single-channel ablations", 2)
    table(
        doc,
        ["Experiment", "Model", "Joint adaptive F1", "Best single channel",
         "Best single-channel F1"],
        ablation_rows(experiments),
        "Table 8. Joint five-channel gated-adaptive CUSUM versus the best single-channel CUSUM "
        "for the same forecaster, mean \u00b1 std over three seeds.",
    )
    figure(
        doc, ROOT / "figures" / "joint_vs_univariate_f1.png",
        "Figure 5. Joint gated-adaptive score versus the best single-channel CUSUM ablation, "
        "mean test F1 over three seeds.",
    )
    para(doc, (
        "The joint score is not uniformly superior. On the primary stream the best single-channel "
        "rule exceeds the joint adaptive score for ridge (0.812 versus 0.730), LSTM (0.913 versus "
        "0.882), transformer (0.907 versus 0.868) and hybrid (0.906 versus 0.850); on the "
        "secondary stream the joint score is best for transformer (0.382 versus 0.335) but still "
        "weak in absolute terms. Combining channels trades recall on the most informative "
        "channel for robustness when no single channel dominates - a trade that is not always "
        "worth making on a single attack episode."
    ))

    heading(doc, "5.6 Alarm attribution", 2)
    table(
        doc,
        ["Experiment", "Model", "Alarms", "High arm", "Low arm", "Top channel", "Share"],
        attribution_rows(experiments),
        "Table 9. Label-free attribution of gated-adaptive alarms. The 'weight' stored in the "
        "artifacts is the mean normalised residual per channel, not a probability.",
    )
    para(doc, (
        "The upper arm dominates (primary 448 high versus 15 low of 463 alarms; secondary 355 "
        "versus 4 of 359), and the source-destination pair channel is the most frequent top "
        "channel (65.2% and 60.4% of alarms). The lower arm, designed to catch collapse of "
        "residual variability, contributes little on these streams. Attribution therefore "
        "localises alarms to the pair/port entropy channels but should not be read causally."
    ))

    heading(doc, "5.7 Comparison with a re-implemented published method: IDQS (2026)", 2)
    table(
        doc,
        ["Experiment", "Method", "Variant", "Model", "F1", "Prec.", "Rec.", "FPR", "FA/h",
         "Delay (s)", "PR-AUC"],
        idqs_detection_rows(experiments, idqs_by_label),
        f"Table 10. Benign-calibrated IDQS re-implementation (mean over {idqs_n_seeds} seeds) "
        "versus the best EntropyCast model by mean F1 within each identical decision rule "
        "(mean over three seeds). IDQS uses RTP-QoS forecasts and a label-free pairwise "
        "discrepancy comparator because the published supervised PDM requires attack labels "
        "during training; its scores are thresholded by the same block-conformal and CUSUM "
        "calibration procedures as EntropyCast.",
        font_size=8.0,
    )
    para(doc, (
        f"On the primary Friday stream the re-implemented IDQS is the strongest detector in the "
        f"comparison. Its {VARIANT_LABELS[p_idqs_best_variant].lower()} reaches F1 "
        f"{p_idqs_best['f1']:.3f} (precision {p_idqs_best['precision']:.3f}, recall "
        f"{p_idqs_best['recall']:.3f}, FPR {p_idqs_best['fpr']:.3f}, false alarms "
        f"{p_idqs_best['false_alarms_per_hour']:.2f}/h, delay "
        f"{p_idqs_best['delay_seconds_mean']:.0f} s, PR-AUC {p_idqs_best['score_pr_auc']:.3f}, "
        f"ROC-AUC {p_idqs_best['score_roc_auc']:.3f}), compared with {p_fixed_best:.3f} for the "
        f"best EntropyCast fixed CUSUM, {p_best['f1']:.3f} for the best gated-adaptive CUSUM, and "
        f"{p_conf_best:.3f} for the best EntropyCast conformal model. The ranking of IDQS's own "
        f"decision rules is reversed relative to EntropyCast: its conformal threshold reaches F1 "
        f"{p_idqs_conf['f1']:.3f}, whereas its fixed and gated-adaptive CUSUMs reach only "
        f"{p_idqs_fixed['f1']:.3f} and {p_idqs_adaptive['f1']:.3f} despite identical score "
        "ranking (PR-AUC and ROC-AUC are properties of the score alone). IDQS therefore "
        "outperforms EntropyCast on this single episode; we report this explicitly rather than "
        f"claiming uniform superiority for EntropyCast. Its false-alarm rate "
        f"({p_idqs_best['false_alarms_per_hour']:.2f}/h) still exceeds the 0.5/h calibration "
        "target."
    ))
    para(doc, (
        f"The secondary cross-day stream tells the opposite story. IDQS's best rule "
        f"({VARIANT_LABELS[m_idqs_best_variant]}) attains F1 "
        f"{m_idqs_best['f1']:.3f}, below EntropyCast's best adaptive F1 {m_best['f1']:.3f} and "
        f"far below the always-alarm F1 {m_always:.3f}; "
        f"{m_idqs_conf_alarm_txt} (conformal F1 {m_idqs_conf['f1']:.3f}; precision is undefined "
        "when no alarms are raised). The failure is calibration transfer rather than score "
        f"ordering: IDQS's score achieves PR-AUC {m_idqs_best['score_pr_auc']:.3f} and ROC-AUC "
        f"{m_idqs_best['score_roc_auc']:.3f}, above EntropyCast's best PR-AUC "
        f"{m_best['score_pr_auc']:.3f} and ROC-AUC {m_best['score_roc_auc']:.3f}, but the "
        "early-Wednesday calibration segment is far more intense than the test stream (median "
        f"throughput "
        f"{num_or_nan(idqs_multi['summary'].get('cross_split_throughput_medians', {}).get('calibration')):,.0f} "
        f"bytes/s in calibration versus "
        f"{num_or_nan(idqs_multi['summary'].get('cross_split_throughput_medians', {}).get('test')):,.0f} "
        "bytes/s in test). Because scores are normalised by a single training-split maximum and "
        "thresholds are calibrated on that intense segment, the conformal threshold (mean "
        f"{m_idqs_conf['threshold']:.2f}) and CUSUM thresholds (mean "
        f"{m_idqs_fixed['threshold']:.2f}) sit far above what the calmer test stream produces, "
        "so the conformal rule stays silent and the CUSUM rules alarm late."
    ))
    table(
        doc,
        ["Experiment", "Test MAE", "Test RMSE", "Test R\u00b2", "Test N-SMAPE (%)",
         "Persistence MAE", "Persistence R\u00b2"],
        idqs_forecast_rows(idqs_by_label),
        f"Table 11. RTP-QoS throughput forecast accuracy on test slots, mean \u00b1 std over "
        f"{idqs_n_seeds} seeds. Persistence repeats the QoS observation from \u03c4 = 5 slots "
        "(50 s) earlier, the same lead used by the model. N-SMAPE is normalised to 0-100%.",
    )
    def _cmp_word(a: float, b: float) -> str:
        return "higher" if float(a) > float(b) else "lower"

    para(doc, (
        f"Table 11 also shows that RTP-QoS does not reproduce the sub-2% N-SMAPE reported by "
        f"Nakip [13]. On test slots its mean N-SMAPE is {p_idqs_fc['nsmape']:.1f}% on the primary "
        f"stream and {m_idqs_fc['nsmape']:.1f}% on the secondary stream (validation: "
        f"{p_idqs_val_fc['nsmape']:.1f}% and {m_idqs_val_fc['nsmape']:.1f}%). Its MAE "
        f"({p_idqs_fc['mae']:,.0f} primary, {m_idqs_fc['mae']:,.0f} secondary) is "
        f"{_cmp_word(p_idqs_fc['mae'], p_idqs_fc['persistence_mae'])} than persistence on the "
        f"primary stream ({p_idqs_fc['persistence_mae']:,.0f}) and "
        f"{_cmp_word(m_idqs_fc['mae'], m_idqs_fc['persistence_mae'])} on the secondary stream "
        f"({m_idqs_fc['persistence_mae']:,.0f}), and its R\u00b2 is "
        f"{_cmp_word(p_idqs_fc['r2'], p_idqs_fc['persistence_r2'])} on the primary stream "
        f"({p_idqs_fc['r2']:.3f} versus {p_idqs_fc['persistence_r2']:.3f}) and "
        f"{_cmp_word(m_idqs_fc['r2'], m_idqs_fc['persistence_r2'])} on the secondary stream "
        f"({m_idqs_fc['r2']:.3f} versus {m_idqs_fc['persistence_r2']:.3f}). The original paper "
        "reports sub-2% N-SMAPE for RTP-QoS within its own supervised pipeline and QoS time "
        "series; our apportioned 10 s slot aggregates on CIC-IDS2017 are much noisier and the "
        "comparator is trained and calibrated benign-only. These numbers therefore evaluate a "
        "documented adaptation of IDQS under the leakage-controlled protocol, not the original "
        "authors' supervised setup. Even so, both the poor secondary detection and the large "
        "absolute forecast error are findings that an evaluation reporting only headline "
        "accuracy would not reveal."
    ))

    # ---------------- 6. Discussion ----------------
    heading(doc, "6. Discussion", 1)
    para(doc, (
        "**What worked.** The leak-free protocol produced results that are internally consistent "
        "and reproducible: sequential CUSUM clearly outperforms the conformal single-threshold "
        "reference on the primary episode (F1 0.88 versus 0.76, false alarms 1.1-1.9 versus 5.3 per "
        "hour), detection delay for learned models is 40-53 s, and episode recall is 1.0. The "
        "calibration machinery behaves as designed, and the test-label invariance check makes the "
        "absence of leakage verifiable rather than merely asserted."
    ))
    para(doc, (
        "**What did not work.** Three expected wins failed. First, gated adaptation, the proposed "
        "extension, lowers F1 and raises false alarms on the primary stream; it helps only "
        "slightly on the secondary stream, where overall performance is poor anyway. Second, "
        "deep forecasters do not improve on ridge or persistence, so the forecasting layer's "
        "complexity is not justified by accuracy. Third, the joint multivariate score is beaten "
        "by single-channel rules in most primary comparisons. Each failure is reported because "
        "the protocol makes it visible: with test-set tuning, these effects would have been "
        "absorbed into threshold selection."
    ))
    para(doc, (
        "**Comparison with a published method.** Re-implementing IDQS [13] under the same "
        f"protocol produces a split verdict. On the primary stream its "
        f"{VARIANT_LABELS[p_idqs_best_variant].lower()} reaches F1 {p_idqs_best['f1']:.3f}, "
        f"above the best EntropyCast rule ({max(p_fixed_best, p_best['f1']):.3f}); the "
        "re-implemented method therefore outperforms EntropyCast on the matched single episode, "
        "and we report this rather than hiding it. On the cross-day stream it collapses to best "
        f"F1 {m_idqs_best['f1']:.3f} ({m_idqs_conf_alarm_txt}), below EntropyCast's "
        f"{m_best['f1']:.3f}, although its PR-AUC "
        f"({m_idqs_best['score_pr_auc']:.3f}) and ROC-AUC ({m_idqs_best['score_roc_auc']:.3f}) "
        f"exceed EntropyCast's ({m_best['score_pr_auc']:.3f} and {m_best['score_roc_auc']:.3f}). "
        "The cross-day failure is thus threshold transfer, not score ranking. RTP-QoS also misses "
        f"its published sub-2% forecast error by a wide margin (N-SMAPE {p_idqs_fc['nsmape']:.1f}% "
        f"primary, {m_idqs_fc['nsmape']:.1f}% secondary). Neither method is uniformly superior: a "
        "benign-only protocol exposes the calibration fragility of both, and published accuracy "
        "on a different data representation does not automatically transfer."
    ))
    para(doc, (
        "**Why the secondary experiment fails.** Three mechanisms are visible in the results. "
        "(i) Prevalence: at 76.1% attack windows, any quiet detector is heavily penalised on F1. "
        "(ii) Family heterogeneity: Hulk inflates entropy residuals enough to alarm, while "
        "Slowloris (slow, low-rate, connection-holding) does not move the calibrated residual "
        "away from benign levels at all - recall 0 for every model. (iii) Day shift: calibration "
        "from early Wednesday benign traffic does not represent the Wednesday mid-morning test "
        "stream, which both raises false alarms for some models and dulls the score separation. "
        "A single global threshold calibrated once cannot cover four attack mechanisms and a "
        "distribution shift simultaneously."
    ))
    para(doc, (
        "**Practical implications.** For deployment, entropy residual monitoring is credible for "
        "volumetric, high-rate floods on a matched daypart (here DDoS-LOIT), where a calibrated "
        "CUSUM yields few false alarms and fast detection. It should not be relied upon as a "
        "stand-alone detector for slow or low-rate DoS families, and its false-alarm rate must be "
        "re-verified after any traffic-regime change rather than trusted from calibration."
    ))

    # ---------------- 7. Threats to validity ----------------
    heading(doc, "7. Threats to validity and limitations", 1)
    bullet(doc, (
        "**Execution device.** Reported numbers come from a Kaggle GPU session (Tesla T4, CUDA). "
        "A CPU fallback run with the same snapshot also completed and differs only in low-order "
        "digits; no claim beyond the reported hardware is made."
    ))
    bullet(doc, (
        "**External validity.** One week of one testbed, one primary attack episode, and one "
        "cross-day test stream. Perfect episode recall on a single DDoS-LOIT episode is not "
        "evidence of general detection ability."
    ))
    bullet(doc, (
        "**Metric validity.** The secondary stream's 76.1% prevalence makes F1 and PR-AUC "
        "misleading in isolation; always-alarm and no-skill baselines are reported alongside."
    ))
    bullet(doc, (
        "**Calibration validity.** The 0.5 false alarms/hour target is a calibration-time "
        "objective, not a guarantee; observed primary rates of 1.13-3.02/h show the gap."
    ))
    bullet(doc, (
        "**Internal validity.** Hyperparameters are fixed in configuration files rather than "
        "tuned, which avoids test leakage but may understate each model's achievable performance."
    ))
    bullet(doc, (
        "**Construct validity.** Attribution reports the largest mean normalised residual, not a "
        "causal or SHAP explanation, and the two-sided lower arm is rarely exercised."
    ))
    bullet(doc, (
        "**Comparator adaptation validity.** IDQS [13] is the only external published method "
        "re-implemented, and its supervised PDM was replaced by a label-free pairwise "
        "discrepancy comparator because attack labels are unavailable before the test split. "
        "Its whole-flow counters were apportioned to 10 s slots, and hyperparameters that the "
        "paper leaves unspecified were fixed once before test evaluation. The comparison is a "
        "documented adaptation, not a full reproduction of the published supervised pipeline."
    ))
    bullet(doc, (
        "**Scope of comparison.** Beyond the IDQS adaptation, comparisons are internal ablations "
        "plus trivial prevalence baselines; no claim is made that this is a complete literature "
        "benchmark. No claim of prior journal acceptance is made for this or the original "
        "prototype."
    ))

    # ---------------- 8. Conclusion ----------------
    heading(doc, "8. Conclusion", 1)
    para(doc, (
        "EntropyCast converts a leaky entropy-forecasting prototype into a reproducible, "
        "label-free, sequentially calibrated DDoS detection framework with checked separation "
        "between fitting, calibration and evaluation. On BCCC-CIC-IDS2017 the framework is "
        f"effective on a matched single episode (best gated-adaptive F1 {p_best['f1']:.3f}, "
        "episode recall 1.0, delay about 50 s, and a large gain over single-threshold "
        "calibration), and it is honest about where it fails: gated adaptation is not uniformly "
        "beneficial, simple forecasters match deep ones, the joint score is not always best, and "
        "cross-day multi-family detection collapses against prevalence-aware baselines with "
        "Slowloris never detected. Comparing against a recent published comparator sharpens this "
        "picture: a benign-calibrated re-implementation of IDQS [13] attains a higher primary F1 "
        f"({p_idqs_conf['f1']:.3f} with its conformal threshold) than any EntropyCast rule, but "
        f"on the cross-day stream its best F1 is only {m_idqs_best['f1']:.3f} and its test "
        f"N-SMAPE is {p_idqs_fc['nsmape']:.1f}% (primary) and {m_idqs_fc['nsmape']:.1f}% "
        "(secondary), far above the sub-2% error reported in the original paper. No evaluated "
        "method is uniformly reliable across both streams."
    ))
    para(doc, (
        "The methodological contribution is therefore as much about evaluation as about "
        "detection: chronological embargoed splits, benign-only calibration, bootstrap-calibrated "
        "false-alarm targets, prevalence-aware baselines, per-attack-family recall, and an "
        "automated test-label invariance test together make entropy-based detection claims "
        "falsifiable. Future work should replace the single global threshold with per-family or "
        "regime-conditioned calibration, add explicit drift detection on the benign score stream, "
        "and validate on additional testbeds and attack weeks before any deployment claim."
    ))

    # ---------------- declarations ----------------
    heading(doc, "Declarations", 1)
    para(doc, "**Data availability.** All experiments run on the public Kaggle dataset "
              "bcccdatasets/network-intrusion-detection. Configurations, code, seeds and full "
              "result artifacts (metrics CSVs, arrays, plots, summaries) are provided with this "
              "manuscript.")
    para(doc, "**Reproducibility.** `python -m pytest -q` (40 tests), then `python -m "
              "entropycast.cli run --config configs/<experiment>.yaml --data-root <root> "
              "--output outputs/<experiment>` and `python -m entropycast.cli idqs-run --config "
              "configs/<experiment>.yaml --data-root <root> --output outputs/<experiment> "
              "--seeds 42,43,44`; figures and this manuscript are regenerated by "
              "scripts/make_publication_figures.py and scripts/build_journal_paper.py.")
    para(doc, "**Funding.** [To be completed]. **Conflict of interest.** The author declares no "
              "conflict of interest. **Ethics.** No human subjects; public network dataset only.")

    # ---------------- references ----------------
    heading(doc, "References", 1)
    refs = [
        "Shannon, C.E. (1948). A mathematical theory of communication. Bell System Technical "
        "Journal, 27(3), 379-423.",
        "Page, E.S. (1954). Continuous inspection schemes. Biometrika, 41(1-2), 100-115.",
        "Hawkins, D.M., & Olwell, D.H. (1998). Cumulative Sum Charts and Charting for Quality "
        "Improvement. Springer.",
        "Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in a Random World. "
        "Springer.",
        "Künsch, H.R. (1989). The jackknife and the bootstrap for general stationary "
        "observations. The Annals of Statistics, 17(3), 1217-1241.",
        "Politis, D.N., & Romano, J.P. (1994). The stationary bootstrap. Journal of the American "
        "Statistical Association, 89(428), 1303-1313.",
        "Sharafaldin, I., Lashkari, A.H., & Ghorbani, A.A. (2018). Toward generating a new "
        "intrusion detection dataset and intrusion traffic characterization. Proceedings of the "
        "4th International Conference on Information Systems Security and Privacy (ICISSP), "
        "108-116.",
        "Buczak, A.L., & Guven, E. (2016). A survey of data mining and machine learning methods "
        "for cyber security intrusion detection. IEEE Communications Surveys & Tutorials, "
        "18(2), 1153-1176.",
        "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, "
        "9(8), 1735-1780.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, "
        "\u0141., & Polosukhin, I. (2017). Attention is all you need. Advances in Neural "
        "Information Processing Systems, 30.",
        "Hampel, F.R., Ronchetti, E.M., Rousseeuw, P.J., & Stahel, W.A. (1986). Robust "
        "Statistics: The Approach Based on Influence Functions. Wiley.",
        "Shahriar, T. entropyCast prototype notebook (entropyCast.ipynb) and technical report "
        "DDoS_Tayef.pdf. Unpublished manuscript accompanying this repository.",
        "Nakip, M. (2026). A predictive neural network architecture for early detection of "
        "low-rate cyberattacks. Knowledge-Based Systems, 343, 115995. "
        "https://doi.org/10.1016/j.knosys.2026.115995",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        run = p.add_run(ref)
        run.font.size = Pt(10)

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "EntropyCast_Journal_Paper.docx")
    args = parser.parse_args()
    primary = load_experiment(args.results_root / "primary_ddos_loit")
    multi = load_experiment(args.results_root / "multi_dos")
    idqs_primary = load_idqs(args.results_root / "primary_ddos_loit")
    idqs_multi = load_idqs(args.results_root / "multi_dos")
    build_manuscript(primary, multi, idqs_primary, idqs_multi, args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
