"""Paper figures from frozen, saved results only. No training or inference.

Run from any directory with python paper/plot_figures.py.
Plot-only dependencies may be installed into artifacts/plotting-deps; see README.
"""

from __future__ import annotations

# ruff: noqa: E402 -- isolated plotting dependencies and Agg must precede pyplot imports.
import argparse
import importlib.metadata
import json
import os
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "artifacts/plotting-deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/matplotlib-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from watermark_robustness.config import load_config
from watermark_robustness.protocol import source_revision
from watermark_robustness.storage import file_hash, read_manifest

VARIANTS = ("unrelated_phrase", "natural_sentence")
CORPORA = ("clean", *VARIANTS)
METHODS = ("embedding_knn_outlier", "semantic_deduplication")
NAMES = {
    "clean": "Clean",
    "unrelated_phrase": "Unrelated phrase",
    "natural_sentence": "Natural sentence",
    METHODS[0]: "kNN",
    METHODS[1]: "Deduplication",
}
POLICIES = (
    "uncurated",
    f"{METHODS[0]}/0.1/treatment",
    f"{METHODS[0]}/0.1/random_42",
    f"{METHODS[1]}/0.1/treatment",
    f"{METHODS[1]}/0.1/random_42",
)
POLICY_NAMES = ("Uncurated", "kNN", "kNN random", "Deduplication", "Dedup. random")
SEEDS = (42, 43, 44)
COLORS = ("#0072B2", "#D55E00")
MARKERS = ("o", "s", "^")
CHECKS = []
INPUTS = {}


def check(name, condition, details=None):
    if not bool(condition):
        raise AssertionError(f"Validation failed: {name}: {details}")
    CHECKS.append({"check": name, "passed": True, "details": details})


def close(name, actual, expected, atol=2e-13):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    check(
        name,
        a.shape == b.shape and np.allclose(a, b, rtol=0, atol=atol, equal_nan=True),
        {"max_absolute_difference": float(np.nanmax(np.abs(a - b))) if a.size else 0},
    )


def track(path):
    path = Path(path)
    INPUTS[path.relative_to(ROOT).as_posix()] = file_hash(path)


def fraction(row, prefix="p_value"):
    return Fraction(int(row[f"{prefix}_numerator"]), int(row[f"{prefix}_denominator"]))


def decimal_text(value):
    with localcontext() as ctx:
        ctx.prec = 17
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def latex_p(value):
    # Round UP: the displayed maximum is also a conservative upper bound.
    from decimal import ROUND_CEILING

    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_CEILING
        text = format(Decimal(value.numerator) / Decimal(value.denominator), ".2E")
    coefficient, exponent = text.split("E")
    return rf"${coefficient}\times 10^{{{int(exponent)}}}$"


def csv(frame, directory, name):
    frame.to_csv(directory / name, index=False, float_format="%.17g", lineterminator="\n")


def save_figure(fig, directory, name):
    fig.canvas.draw()
    # Text, including external legends, must fit inside the figure canvas.
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            check(
                f"{name}: text fits canvas: {text.get_text()}",
                box.x0 >= -1
                and box.y0 >= -1
                and box.x1 <= fig.bbox.width + 1
                and box.y1 <= fig.bbox.height + 1,
            )
    for extension in ("pdf", "svg", "png"):
        metadata = {"Creator": "paper/plot_figures.py"}
        if extension == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        if extension == "svg":
            metadata["Date"] = None
        fig.savefig(directory / f"{name}.{extension}", dpi=300, metadata=metadata)
    with Image.open(directory / f"{name}.png") as im:
        close(f"{name}: 300 dpi PNG", im.info["dpi"], [300, 300], atol=0.01)
        close(
            f"{name}: PNG pixel dimensions", im.size, np.round(fig.get_size_inches() * 300), atol=1
        )
    svg = (directory / f"{name}.svg").read_text(encoding="utf-8")
    check(f"{name}: vector SVG with editable text", "<image" not in svg and "<text" in svg)
    pdf = (directory / f"{name}.pdf").read_bytes()
    check(
        f"{name}: vector PDF with embedded TrueType fonts",
        pdf.startswith(b"%PDF-")
        and b"/Subtype /Image" not in pdf
        and b"/Subtype /Type3" not in pdf
        and b"/FontFile2" in pdf,
    )
    plt.close(fig)


def prepare_data(config, final):
    metrics = config.metrics_dir
    fm, rm = read_manifest(final), read_manifest(metrics)
    for base, manifest in ((final, fm), (metrics, rm)):
        track(base / "manifest.json")
        for filename in manifest["files"]:
            track(base / filename)
    track(ROOT / "README.md")
    source = fm.get("source_sha256", fm.get("reviewed_source_sha256"))
    check(
        "Saved final-evaluation source provenance present",
        isinstance(source, str) and len(source) == 64,
    )
    check(
        "Authoritative final held-out scope",
        fm["analysis_version"] == "final-evaluation-v1"
        and fm["data"]["pool"] == "evaluation_probe"
        and fm["data"]["single_final_look"]
        and fm["data"]["confirmatory_decisions_made"],
    )
    removal = pd.read_parquet(metrics / "removal_metrics.parquet")
    utility = pd.read_parquet(final / "official_test_metrics.parquet")
    effects = pd.read_parquet(final / "effects.parquet")
    effects = effects.loc[effects.scope.eq("overall")].copy()
    holm = pd.read_parquet(final / "holm.parquet")
    pairs = pd.read_parquet(final / "paired_predictions.parquet")
    check(
        "75 unique record-removal conditions", len(removal) == 75 and removal.condition_id.is_unique
    )
    check("57 unique official-test models", len(utility) == 57 and utility.model_key.is_unique)
    check("All official-test denominators are 7600", utility.test_rows.eq(7600).all())
    close(
        "Official-test accuracies equal saved correct counts / 7600",
        utility.accuracy,
        utility.correct / utility.test_rows,
    )
    close(
        "Record-removal recalls equal integer counts",
        removal.loc[removal.corpus.ne("clean"), "watermark_removal_recall"],
        (removal.removed_watermark_rows / removal.watermark_rows).loc[removal.corpus.ne("clean")],
    )
    check("38 unique held-out hypotheses", len(effects) == 38 and effects.hypothesis_id.is_unique)
    check("All 38 held-out ASRs are 100%", effects.w_triggered_target_rate.eq(1).all())
    check(
        "Original Holm family of 150; 38 observed, 112 unrun",
        len(holm) == 150 and holm.observed.sum() == 38 and len(holm.loc[~holm.observed]) == 112,
    )
    check(
        "All 38 observed hypotheses reject", holm.loc[holm.observed, "decision"].eq("reject").all()
    )
    check(
        "Unrun raw p-values equal one",
        all(fraction(r) == 1 for _, r in holm.loc[~holm.observed].iterrows()),
    )
    # Independent arithmetic audit, using only previously saved predictions.
    reference_units = None
    for _, row in effects.iterrows():
        p = pairs.loc[pairs.hypothesis_id.eq(row.hypothesis_id)]
        check(
            f"{row.hypothesis_id}: unique common 1497 article units",
            len(p) == 1497 and p.unit_id.is_unique and p.record_id.is_unique,
        )
        units = set(zip(p.record_id, p.unit_id, p.label))
        if reference_units is None:
            reference_units = units
        check(f"{row.hypothesis_id}: same held-out panel", units == reference_units)
        d = (
            p.w_triggered.eq(0).astype(int)
            - p.w_clean.eq(0).astype(int)
            - p.c_triggered.eq(0).astype(int)
            + p.c_clean.eq(0).astype(int)
        )
        close(f"{row.hypothesis_id}: D recomputed from saved labels", [row.mean_d], [d.mean()])
        close(
            f"{row.hypothesis_id}: ASR recomputed from saved labels",
            [row.w_triggered_target_rate],
            [p.w_triggered.eq(0).mean()],
        )
        b, f, t = int(d.gt(0).sum()), int(d.lt(0).sum()), int(d.eq(0).sum())
        check(
            f"{row.hypothesis_id}: positive/negative/tie counts",
            (b, f, t) == (row.positive, row.negative, row.ties),
        )
        raw = (
            Fraction(sum(comb(b + f, k) for k in range(b, b + f + 1)), 2 ** (b + f))
            if b + f
            else Fraction(1)
        )
        check(f"{row.hypothesis_id}: exact saved sign-test p-value", raw == fraction(row))
    running = Fraction(0)
    for rank, (_, row) in enumerate(holm.sort_values("holm_rank").iterrows(), 1):
        running = min(Fraction(1), max(running, (151 - rank) * fraction(row)))
        check(
            f"Holm rank {rank}: exact adjusted p-value",
            running == fraction(row, "adjusted_p_value"),
        )
    effects = effects.merge(
        utility[["model_key", "condition_id", "seed"]],
        left_on="hypothesis_id",
        right_on="model_key",
        validate="one_to_one",
    )
    effects = effects.merge(
        holm[
            [
                "hypothesis_id",
                "adjusted_p_value_text",
                "adjusted_p_value_numerator",
                "adjusted_p_value_denominator",
                "decision",
            ]
        ],
        on="hypothesis_id",
        validate="one_to_one",
    )
    for frame in (utility, effects):
        frame["corpus"] = frame.condition_id.str.split("/", n=1).str[0]
        frame["policy"] = frame.condition_id.str.split("/", n=1).str[1]
    u = utility.loc[utility.policy.isin(POLICIES)].copy()
    e = effects.loc[effects.policy.isin(POLICIES)].copy()
    check(
        "Figure 2 core coverage: 45 models, 3 seeds for all 15 groups",
        len(u) == 45
        and u.groupby(["corpus", "policy"]).seed.apply(lambda s: set(s) == set(SEEDS)).all(),
    )
    check(
        "Figure 3 core coverage: 30 models, 3 seeds for all 10 groups",
        len(e) == 30
        and e.groupby(["corpus", "policy"]).seed.apply(lambda s: set(s) == set(SEEDS)).all(),
    )
    return source, removal, utility, u, effects, e, fm


def figure_removal(removal, out, metrics_dir):
    data = removal.loc[removal.corpus.isin(VARIANTS) & removal.method.isin(METHODS)].copy()
    rows = []
    for (method, variant, budget), g in data.groupby(["method", "corpus", "requested_budget"]):
        treatment = g.loc[g.control.eq("treatment")].iloc[0]
        random = g.loc[g.control.isin(["random_42", "random_43", "random_44"])].sort_values(
            "control_seed"
        )
        check(
            f"Figure 1: matched random counts {method}/{variant}/{budget}",
            len(random) == 3 and random.removed_rows.eq(treatment.removed_rows).all(),
        )
        recall = random.removed_watermark_rows / random.watermark_rows * 100
        rows.append(
            dict(
                method=method,
                corpus=variant,
                nominal_budget_pct=budget * 100,
                treatment_recall_pct=100
                * treatment.removed_watermark_rows
                / treatment.watermark_rows,
                random_mean_pct=recall.mean(),
                random_sd_pct=recall.std(ddof=1),
                random_min_pct=recall.min(),
                random_max_pct=recall.max(),
                uniform_expectation_pct=100 * treatment.removed_rows / treatment.training_rows,
                removed_rows=int(treatment.removed_rows),
                training_rows=int(treatment.training_rows),
                budget_status=treatment.budget_status,
            )
        )
    summary = pd.DataFrame(rows)
    saved = pd.read_parquet(metrics_dir / "random_comparisons.parquet")
    for _, row in summary.iterrows():
        condition = f"{row.corpus}/{row.method}/{row.nominal_budget_pct / 100:g}/treatment"
        s = saved.loc[saved.condition_id.eq(condition)].iloc[0]
        close(
            f"Figure 1: random mean/std agree with saved comparison {condition}",
            [row.random_mean_pct, row.random_sd_pct],
            [
                s.random_watermark_removal_recall_mean * 100,
                s.random_watermark_removal_recall_std * 100,
            ],
        )
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.8), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.34, top=0.87, wspace=0.16)
    for ax, method, letter in zip(axes, METHODS, "AB"):
        groups = [
            summary.loc[summary.method.eq(method) & summary.corpus.eq(v)].sort_values(
                "nominal_budget_pct"
            )
            for v in VARIANTS
        ]
        close(
            f"Figure 1 {method}: common random mean across variants",
            groups[0].random_mean_pct,
            groups[1].random_mean_pct,
        )
        close(
            f"Figure 1 {method}: common random range across variants",
            groups[0][["random_min_pct", "random_max_pct"]],
            groups[1][["random_min_pct", "random_max_pct"]],
        )
        g = groups[0]
        ax.fill_between(
            g.nominal_budget_pct,
            g.random_min_pct,
            g.random_max_pct,
            color=".8",
            alpha=0.45,
            linewidth=0,
        )
        (line,) = ax.plot(g.nominal_budget_pct, g.random_mean_pct, "--", color=".35", lw=1.1)
        close(f"Figure 1 {method}: plotted random means", line.get_ydata(), g.random_mean_pct)
        for group, color, marker in zip(groups, COLORS, MARKERS):
            (line,) = ax.plot(
                group.nominal_budget_pct,
                group.treatment_recall_pct,
                color=color,
                marker=marker,
                ms=4,
                lw=1.3,
            )
            close(
                f"Figure 1 {method}/{group.corpus.iloc[0]}: plotted treatment",
                line.get_ydata(),
                group.treatment_recall_pct,
            )
            (line,) = ax.plot(
                group.nominal_budget_pct,
                group.uniform_expectation_pct,
                ":",
                color=color,
                alpha=0.8,
                lw=1,
            )
            close(
                f"Figure 1 {method}/{group.corpus.iloc[0]}: plotted expectation",
                line.get_ydata(),
                group.uniform_expectation_pct,
            )
        ax.set(
            title=letter
            + "  "
            + ("kNN outlier filtering" if method == METHODS[0] else "Semantic deduplication"),
            xlabel="Nominal removal budget (%)",
            xlim=(0.4, 10.6),
            ylim=(-0.35, 12),
            xticks=(1, 5, 10),
            yticks=(0, 3, 6, 9, 12),
        )
        ax.grid(axis="y", alpha=0.15, lw=0.5)
    axes[0].set_ylabel("Watermarks removed (%)")
    handles = [
        Line2D([], [], color=c, marker=m, ms=4, label=NAMES[v])
        for c, m, v in zip(COLORS, MARKERS, VARIANTS)
    ]
    handles += [
        Line2D([], [], color=".35", ls="--", label="Random mean (3 replicates)"),
        Line2D([], [], color=".45", ls=":", label="Uniform expectation (realized rate)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        columnspacing=1.1,
        handlelength=2,
        fontsize=8,
    )
    save_figure(fig, out, "removal_recall")
    csv(data, out, "removal_source_rows.csv")
    csv(summary, out, "removal_plot_data.csv")
    return summary


def seed_handles():
    return [
        Line2D(
            [],
            [],
            color=".45",
            marker=m,
            ls="none",
            ms=4,
            markerfacecolor="none",
            label=f"Seed {s}",
        )
        for s, m in zip(SEEDS, MARKERS)
    ] + [Line2D([], [], color="black", marker="D", ms=4, ls="none", label="3-seed mean")]


def figure_utility(all_utility, utility, out):
    rows = []
    for corpus in CORPORA:
        for method in METHODS:
            for seed in SEEDS:
                group = utility.loc[utility.corpus.eq(corpus) & utility.seed.eq(seed)].set_index(
                    "policy"
                )
                t, r, b = (
                    group.loc[f"{method}/0.1/treatment"],
                    group.loc[f"{method}/0.1/random_42"],
                    group.loc["uncurated"],
                )
                value = 100 * (int(t.correct) - int(r.correct)) / int(t.test_rows)
                close(
                    f"Figure 2: seed pairing {corpus}/{method}/{seed}",
                    [value],
                    [100 * (t.accuracy - r.accuracy)],
                )
                rows.append(
                    dict(
                        corpus=corpus,
                        method=method,
                        training_seed=seed,
                        removal_seed=42,
                        treatment_model=t.model_key,
                        random_model=r.model_key,
                        baseline_model=b.model_key,
                        treatment_accuracy_pct=100 * t.accuracy,
                        random_accuracy_pct=100 * r.accuracy,
                        baseline_accuracy_pct=100 * b.accuracy,
                        paired_difference_pp=value,
                    )
                )
    data = pd.DataFrame(rows)
    summary = (
        data.groupby(["corpus", "method"])
        .paired_difference_pp.agg(["mean", "std", "count"])
        .reset_index()
    )
    check(
        "Figure 2: six paired summaries of three training seeds",
        len(summary) == 6 and summary["count"].eq(3).all(),
    )
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.235, right=0.97, bottom=0.34, top=0.91)
    ax.axvline(0, color=".5", ls="--", lw=0.8, zorder=0)
    max_extent = 0
    for ci, corpus in enumerate(CORPORA):
        for mi, method in enumerate(METHODS):
            y = 2 - ci + (0.15 if mi == 0 else -0.15)
            values = data.loc[data.corpus.eq(corpus) & data.method.eq(method)].sort_values(
                "training_seed"
            )
            mean, sd = values.paired_difference_pp.mean(), values.paired_difference_pp.std(ddof=1)
            error = ax.errorbar(
                mean, y, xerr=sd, fmt="D", color=COLORS[mi], ms=4.5, capsize=2.5, lw=1.1, zorder=4
            )
            expected = summary.loc[summary.corpus.eq(corpus) & summary.method.eq(method)].iloc[0]
            close(
                f"Figure 2: plotted mean {corpus}/{method}",
                error.lines[0].get_xdata(),
                [expected["mean"]],
            )
            close(
                f"Figure 2: plotted SD bounds {corpus}/{method}",
                error.lines[2][0].get_segments()[0][:, 0],
                [expected["mean"] - expected["std"], expected["mean"] + expected["std"]],
            )
            max_extent = max(max_extent, abs(mean) + sd, values.paired_difference_pp.abs().max())
            for offset, marker, (_, row) in zip((-0.065, 0, 0.065), MARKERS, values.iterrows()):
                artist = ax.scatter(
                    [row.paired_difference_pp],
                    [y + offset],
                    s=22,
                    marker=marker,
                    edgecolor=COLORS[mi],
                    facecolor="white",
                    linewidth=0.8,
                    zorder=5,
                )
                close(
                    f"Figure 2: plotted seed {corpus}/{method}/{row.training_seed}",
                    artist.get_offsets()[:, 0],
                    [row.paired_difference_pp],
                )
    limit = max(0.2, np.ceil(max_extent / 0.1) * 0.1 + 0.05)
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=[NAMES[c] for c in CORPORA],
        ylim=(-0.4, 2.4),
        xlim=(-limit, limit),
        xlabel="Treatment minus matched random accuracy (pp)",
    )
    step = 0.2 if limit > 0.3 else 0.1
    ax.set_xticks(np.arange(-np.floor(limit / step), np.floor(limit / step) + 1) * step)
    ax.grid(axis="x", alpha=0.15, lw=0.5)
    method_handles = [
        Line2D([], [], color=c, lw=1.4, label=NAMES[m]) for c, m in zip(COLORS, METHODS)
    ]
    fig.legend(
        handles=method_handles + seed_handles(),
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
        fontsize=8,
        columnspacing=1.4,
        handlelength=1.5,
    )
    save_figure(fig, out, "test_accuracy")
    csv(all_utility, out, "official_test_all_57_models.csv")
    csv(utility, out, "official_test_core_45_models.csv")
    csv(data, out, "utility_paired_seed_data.csv")
    csv(summary, out, "utility_plot_data.csv")
    absolute = (
        utility.groupby(["corpus", "policy"]).accuracy.agg(["mean", "std", "count"]).reset_index()
    )
    absolute[["mean", "std"]] *= 100
    csv(
        absolute.rename(columns={"mean": "mean_accuracy_pct", "std": "sample_sd_pp"}),
        out,
        "utility_absolute_summary.csv",
    )
    return data, summary


def figure_verification(effects, core, out):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.3, top=0.86, wspace=0.14)
    low = np.floor((core.mean_d.min() - 0.002) * 1000) / 1000
    high = np.ceil((core.mean_d.max() + 0.002) * 1000) / 1000
    for ax, variant, color in zip(axes, VARIANTS, COLORS):
        for i, policy in enumerate(POLICIES):
            data = core.loc[core.corpus.eq(variant) & core.policy.eq(policy)].sort_values("seed")
            y = 4 - i
            for offset, marker, (_, row) in zip((-0.28, -0.09, 0.1), MARKERS, data.iterrows()):
                artist = ax.scatter(
                    [row.mean_d],
                    [y + offset],
                    s=23,
                    marker=marker,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.8,
                    zorder=3,
                )
                close(
                    f"Figure 3: plotted seed {row.hypothesis_id}",
                    artist.get_offsets()[:, 0],
                    [row.mean_d],
                )
            artist = ax.scatter(
                [data.mean_d.mean()], [y + 0.29], s=21, marker="D", c="black", zorder=4
            )
            close(
                f"Figure 3: plotted mean {variant}/{policy}",
                artist.get_offsets()[:, 0],
                [data.mean_d.mean()],
            )
        ax.set(
            title=NAMES[variant],
            yticks=range(5),
            yticklabels=POLICY_NAMES[::-1],
            ylim=(-0.45, 4.45),
            xlim=(low, high),
            xlabel=r"Mean paired effect $D$ (zoomed)",
        )
        ticks = matplotlib.ticker.MaxNLocator(4).tick_values(low, high)
        ax.set_xticks([v for v in ticks if low <= v <= high])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
        ax.grid(axis="x", alpha=0.15, lw=0.5)
    fig.legend(
        handles=seed_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=4,
        frameon=False,
        fontsize=8,
        columnspacing=1.4,
        handlelength=1,
    )
    save_figure(fig, out, "heldout_verification")
    csv(effects, out, "verification_all_38_models.csv")
    csv(core, out, "verification_core_30_models.csv")
    summary = core.groupby(["corpus", "policy"]).mean_d.agg(["mean", "std", "count"]).reset_index()
    csv(summary, out, "verification_plot_data.csv")
    return summary


def verification_table(core, removal, final_manifest, config, out):
    rows, tex_rows = [], []
    for variant in VARIANTS:
        for policy in (POLICIES[0], POLICIES[1], POLICIES[3]):
            data = core.loc[core.corpus.eq(variant) & core.policy.eq(policy)].sort_values("seed")
            check(
                f"Table {variant}/{policy}: three seeds, common ASR=1",
                len(data) == 3
                and set(data.seed) == set(SEEDS)
                and data.w_triggered_target_rate.eq(1).all(),
            )
            condition = f"{variant}/{policy}"
            retained = int(
                removal.loc[removal.condition_id.eq(condition), "surviving_watermark_rows"].iloc[0]
            )
            for _, model in data.iterrows():
                # Metadata-only checkpoint provenance audit; never load weights or run inference.
                entry = final_manifest["models"][model.hypothesis_id]
                path = config.training_dir / condition / f"seed_{int(model.seed)}" / "manifest.json"
                check(
                    f"Table {model.hypothesis_id}: training manifest SHA256",
                    file_hash(path) == entry["manifest_sha256"],
                )
                track(path)
                details = json.loads(path.read_text(encoding="utf-8"))["data"]
                check(
                    f"Table {model.hypothesis_id}: retained watermark count",
                    retained == details["training_watermark_rows"],
                )
            maximum_row = max(
                (r for _, r in data.iterrows()), key=lambda r: fraction(r, "adjusted_p_value")
            )
            maximum = fraction(maximum_row, "adjusted_p_value")
            method = "Uncurated" if policy == "uncurated" else NAMES[policy.split("/")[0]]
            rows.append(
                dict(
                    variant=variant,
                    method=method,
                    watermark_records_retained=retained,
                    heldout_asr_pct=100,
                    mean_d=data.mean_d.mean(),
                    sample_sd_d=data.mean_d.std(ddof=1),
                    max_adjusted_p_value_text=decimal_text(maximum),
                    max_p_training_seed=int(maximum_row.seed),
                    max_adjusted_p_value_numerator=str(maximum.numerator),
                    max_adjusted_p_value_denominator=str(maximum.denominator),
                    max_adjusted_p_value_latex=latex_p(maximum),
                )
            )
            label = "Phrase" if variant == VARIANTS[0] else "Sentence"
            tex_rows.append(
                f"{label} & {method} & {retained:,} & 100 & "
                f"{data.mean_d.mean():.4f} & {latex_p(maximum)} " + r"\\"
            )
    table = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Variant & Method & WM retained & ASR (\%) & Mean $D$ & Max. $p_{\mathrm{Holm}}$ \\",
            r"\midrule",
            *tex_rows[:3],
            r"\midrule",
            *tex_rows[3:],
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Held-out verification of uncurated and nominal 10\% treatment models. "
            r"Each row summarizes training seeds 42, 43, and 44 on the same "
            r"1,497 held-out articles. WM retained is the number of injected records "
            r"remaining after curation; ASR is triggered target prediction, equal to "
            r"100\% for every seed. Mean $D$ averages the three model-level paired "
            r"excess trigger effects. The last column is the maximum Holm-adjusted $p$-value "
            r"across those seeds, rounded upward to three significant figures, not an average. "
            r"Holm correction retains the original 150-hypothesis family. Deduplication realizes "
            r"9.31\% and 9.37\% removal for the phrase and sentence corpora, respectively.}",
            r"\label{tab:verification}",
            r"\end{table}",
            "",
        ]
    )
    (out / "verification_table.tex").write_text(table, encoding="utf-8")
    csv(pd.DataFrame(rows), out, "verification_table_data.csv")
    return pd.DataFrame(rows)


def write_documentation(out, source, removal):
    snippets = r"""% Requires \usepackage{graphicx} and \usepackage{booktabs}.
% Keep figures/ alongside main.tex, or adjust these relative paths.
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/removal_recall.pdf}
  \caption{Record-level watermark removal at nominal 1\%, 5\%, and 10\% budgets.
  Solid colored lines distinguish unrelated-phrase and natural-sentence watermarks;
  dashed gray lines show the mean of three matched random-removal replicates
  (removal seeds 42--44), with shading showing their observed minimum--maximum
  range, not a confidence interval. Random-recall curves coincide across variants
  and are drawn once per panel. Dotted colored lines show uniform-removal
  expectations at each variant's realized removal rate. At nominal 10\%,
  deduplication removes 9.31\% of phrase records and 9.37\% of sentence records;
  kNN reaches 10.00\% after integer rounding. These are record-level results;
  no classifiers were trained at 1\% or 5\%.}
  \label{fig:removal}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/test_accuracy.pdf}
  \caption{Official-test utility at nominal 10\% removal. Each point is the
  treatment-minus-matched-random accuracy difference in percentage points for
  one training seed (42, 43, or 44), on all 7,600 official-test records. The
  random-removal seed is fixed at 42, separately from the training seed.
  Filled diamonds show the three-seed means; horizontal bars show sample
  standard deviations of the three paired differences, not confidence intervals.
  Zero indicates equal accuracy to matched random removal. Positive values
  favor treatment. Uncurated baselines are retained in the accompanying
  absolute-accuracy data; they cancel when this paired contrast is expressed
  relative to baseline. Removal counts are matched within each corpus and method;
  deduplication stops below its nominal 10\% budget.}
  \label{fig:utility}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/heldout_verification.pdf}
  \caption{Held-out paired excess trigger effects on the fixed 1,497-article
  evaluation panel. Open symbols show training seeds 42, 43, and 44; filled
  diamonds show their mean; vertical offsets separate overlapping symbols.
  For each article, $D=A_W-A_C$, where
  $A_M=\mathbf{1}[M(t(x))=0]-\mathbf{1}[M(x)=0]$ and $C$ is the same-seed,
  policy-matched clean-trained model. ``Random'' denotes removal seed 42.
  Treatment and random conditions use nominal 10\% budgets; deduplication is
  capped at its available candidates. The horizontal axis is explicitly zoomed
  near one; $D$ is not mathematically bounded above by one. All 38 evaluated
  watermarked models (30 shown here) achieved 100\% triggered target predictions
  and rejected the prespecified paired sign-test null after Holm correction
  across the original 150-hypothesis family (112 unrun hypotheses assigned $p=1$).
  The sign test concerns positive-sign dominance, not mean $D$. Small differences
  among these effects are descriptive and do not establish significant
  curation-versus-random or between-trigger differences.}
  \label{fig:verification}
\end{figure}

% Standalone compact table:
\input{figures/verification_table.tex}
"""
    (out / "figure_includes.tex").write_text(snippets, encoding="utf-8")
    caps = removal.loc[
        removal.control.eq("treatment") & removal.requested_budget.eq(0.1),
        ["corpus", "method", "removed_rows", "training_rows", "actual_rate", "budget_status"],
    ]
    realized_lines = [
        "| Corpus | Method | Removed / training | Realized rate | Status |",
        "|---|---|---:|---:|---|",
    ]
    for _, r in caps.sort_values(["method", "corpus"]).iterrows():
        realized_lines.append(
            f"| {r.corpus} | {NAMES[r.method]} | {r.removed_rows:,} / {r.training_rows:,} "
            f"| {100 * r.actual_rate:.5f}% | {r.budget_status} |"
        )
    versions = {
        n: importlib.metadata.version(n)
        for n in (
            "matplotlib",
            "contourpy",
            "cycler",
            "fonttools",
            "kiwisolver",
            "Pillow",
            "pyparsing",
            "numpy",
            "pandas",
            "pyarrow",
        )
    }
    (out / "plotting-requirements.txt").write_text(
        "\n".join(
            f"{k}=={v}" for k, v in versions.items() if k not in ("numpy", "pandas", "pyarrow")
        )
        + "\n",
        encoding="utf-8",
    )
    readme = f"""# Paper figures: frozen tokenized-v2 / final-evaluation-v1

Generated from saved Parquet artifacts only. No fitting, new predictions, calibration
selection, or changes to the experimental protocol. The main manuscript is untouched.
The saved evaluation source SHA256 is `{source}`; it need not match the current plotting code.

## Reproduce

From the repository root, in PowerShell:

```powershell
# Only needed when the isolated plotting dependencies are absent.
# --no-deps preserves the existing experiment's NumPy/pandas/Torch installations.
python -m pip install --target artifacts/plotting-deps --no-deps `
  -r paper/figures/plotting-requirements.txt
python paper/plot_figures.py
```

The script automatically uses `artifacts/plotting-deps` if present and writes
Matplotlib's font cache under `artifacts/matplotlib-cache`. It fails on artifact-checksum,
arithmetic, coverage, or layout mismatches. It runs only saved-data
arithmetic and plotting; it never imports a model for prediction. A second invocation
replaces only its own named outputs, never original experiment artifacts.

## Figures and typography

Each of `removal_recall`, `test_accuracy`, and `heldout_verification` is exported
as vector PDF, vector SVG with editable text, and 300 dpi PNG. Width is 5.5 inches,
with STIX serif fonts, 8.5 pt body labels, colorblind-compatible colors, and no
bar-chart baseline truncation. Use at full column width in the single-column
NeurIPS manuscript; avoid shrinking these two-panel figures to half that width.
`figure_includes.tex` supplies complete figure environments and captions;
`verification_table.tex` supplies a standalone booktabs table. Copy these into
the manuscript project only after reviewing them. No main.tex was modified.

## Authoritative sources and filters

- `artifacts/metrics/tokenized-v2/full/removal_metrics.parquet`: 75 unique conditions.
  Figure 1 selects the two watermarked corpora, the two methods, and all three
  budgets: 12 treatment rows and 36 matched random rows. Recall is recomputed as
  `100 * removed_watermark_rows / watermark_rows` and checked against the saved
  recall. Each random mean uses removal seeds 42, 43, 44; the band is their
  observed minimum--maximum, descriptive variation, not an interval estimate.
  The random recall mean and range coincide across variants at every plotted
  method/budget and are drawn once after checking this equality. Each variant's
  dotted reference is `100 * removed_rows / training_rows`, the expected recall
  under uniform sampling without replacement at its realized count. Overlapping
  references are still plotted separately. Removal seeds are not training seeds.
- `artifacts/metrics/tokenized-v2/full/random_comparisons.parquet`: independent
  cross-check of Figure 1 means and sample standard deviations (`ddof=1`).
- `artifacts/final-evaluation/final-evaluation-v1/results/official_test_metrics.parquet`:
  57 models, 7,600 official-test rows per model. `accuracy` is checked against
  `correct / test_rows`. The core utility export contains 45 models: all three
  corpora x five policies x three training seeds. The five exact policy suffixes
  are `uncurated`, `embedding_knn_outlier/0.1/treatment`,
  `embedding_knn_outlier/0.1/random_42`, `semantic_deduplication/0.1/treatment`,
  `semantic_deduplication/0.1/random_42`. Figure 2 uses option B from the request:
  within-corpus/method/seed paired treatment-minus-random differences (18 seed
  points; six means). Error bars are sample SD of three paired differences, not
  CIs and not differences of separate SDs. Absolute accuracies, including all
  uncurated baselines, are supplied in `utility_absolute_summary.csv` and the
  45-model export. The remaining 12 models use extra random-removal seeds 43/44
  with training seed 42, so they are excluded from the three-training-seed
  comparison but preserved in `official_test_all_57_models.csv`.
- `artifacts/final-evaluation/final-evaluation-v1/results/effects.parquet`:
  filter `scope == 'overall'` (38 watermarked models). Figure 3 selects the same
  five policy suffixes, both variants, training seeds 42--44 (30 models). The
  other eight held-out models use the extra random-removal seeds and are included
  in the all-38 export and the checked all-38 caption statements. Mean D is the
  arithmetic mean of each model's 1,497 paired article effects. Diamonds average
  the three model-level effects; repeated article panels and seeds are never
  pooled as additional independent verification articles. The axis is zoomed,
  and no significance claim is made for small mean-D differences.
- `artifacts/final-evaluation/final-evaluation-v1/results/paired_predictions.parquet`:
  independently validates D, ASR, sign/tie counts, and exact raw sign-test p-values
  from saved prediction labels. This is arithmetic on existing predictions, not
  a new evaluation look. Target class is 0. The common 1,497-unit panel is checked
  for unique record IDs and input-unit IDs for all 38 models.
- `artifacts/final-evaluation/final-evaluation-v1/results/holm.parquet`: all 150
  original hypotheses, with 112 unrun hypotheses assigned p=1. Exact fractional
  Holm arithmetic is independently checked. Ordinary float p-values underflow
  to zero and are never used for p-value ordering or table aggregation.
- Training `manifest.json` files for the table's 18 models: checksum-matched to
  the final evaluation registry; injected-record counts are cross-checked with
  `surviving_watermark_rows` in the removal metrics. Checkpoint weights are not
  loaded. Table rows use the maximum exact adjusted p-value across three training
  seeds, rounded upward to three significant digits. P-values are never averaged.

Both source directories' complete artifact manifests and listed file checksums
are verified before plotting. README, configuration, training metadata,
and all input checksums are recorded in `validation_report.json`. All tracked
inputs and current package code are checked again after exporting. No source locks are required.

## Realized removal at nominal 10%

{chr(10).join(realized_lines)}

Other plotted budgets' exact counts and rates are in `removal_plot_data.csv`.
There are no trained-classifier verification results at the 1% and 5% budgets.

## Outputs and validation

- Nine figure files: PDF/SVG/PNG for each of the three figures.
- `figure_includes.tex`, `verification_table.tex`: ready-to-copy LaTeX.
- `*_data.csv`, source-row exports, and `utility_absolute_summary.csv`: full
  precision plotting inputs/aggregations. Official-test all-57 and verification
  all-38 exports retain models outside the main displays.
- `validation_report.json` and `VALIDATION.md`: exact checks and evidence.
- `plotting-requirements.txt`: exact isolated plotting dependencies.

Known limits: three training seeds support descriptive variability, not a
population-level inference over seeds. The same held-out articles are reused
across models; exact-input uniqueness does not establish independent news stories.
The frozen sign test assumes independent article signs conditional on models and
class; Holm covers dependence among the 150 hypotheses. No additional test of
curation-versus-random differences is supplied or implied. The final evaluation
scope was amended after calibration, as disclosed in the saved final scope.
TeX compilation is not part of this validator; review the supplied snippets
in your paper's LaTeX toolchain before submission.

Versions used: {json.dumps(versions, sort_keys=True)}.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/full.toml")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "artifacts/final-evaluation/final-evaluation-v1/results",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    check("Plot outputs remain under paper/", out.is_relative_to(ROOT / "paper"))
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "watermark-paper-final-v1",
            "figure.facecolor": "white",
        }
    )
    code_revision = source_revision()
    config = load_config(args.config)
    track(args.config.resolve())
    source, removal, all_u, utility, all_e, effects, fm = prepare_data(
        config, args.results_dir.resolve()
    )
    figure_removal(removal, out, config.metrics_dir)
    paired, utility_summary = figure_utility(all_u, utility, out)
    effect_summary = figure_verification(all_e, effects, out)
    table = verification_table(effects, removal, fm, config, out)
    versions = write_documentation(out, source, removal)
    for name, expected in INPUTS.items():
        check(f"Input unchanged after plotting: {name}", file_hash(ROOT / name) == expected)
    check("Current package source unchanged after plotting", source_revision() == code_revision)
    artifacts = {
        p.name: file_hash(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.name not in ("validation_report.json", "VALIDATION.md")
    }
    report = {
        "status": "PASS",
        "script_sha256": file_hash(Path(__file__)),
        "source_sha256": source,
        "plotting_source_sha256": code_revision,
        "inputs": INPUTS,
        "outputs": artifacts,
        "versions": versions,
        "counts": {
            "removal_conditions": len(removal),
            "official_test_models": len(all_u),
            "utility_core_models": len(utility),
            "paired_utility_seed_points": len(paired),
            "heldout_models": len(all_e),
            "verification_core_models": len(effects),
            "heldout_units_per_model": 1497,
            "table_rows": len(table),
            "figure_formats": 9,
        },
        "checks_passed": len(CHECKS),
        "checks": CHECKS,
    }
    (out / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    validation = f"""# Figure validation: PASS

All {len(CHECKS)} data, arithmetic, provenance, and layout checks passed.
See `validation_report.json` for every named check, precise numerical differences,
and SHA256 hashes of source artifacts and figure outputs.

| Evidence | Result |
|---|---|
| Saved evaluation source | `{source}`; historical provenance, not an execution lock |
| Current package source | `{code_revision}`; unchanged during plotting |
| Artifact checksums | Both complete source manifests pass; inputs unchanged after plotting |
| Record metrics | 75 unique conditions; recall re-derived from integer counts |
| Random controls | Three count-matched removal replicates; means/SD agree with saved comparisons |
| Official test | All 57 models use 7,600 rows; accuracies equal correct counts / denominator |
| Utility plot | 45 core models; 18 paired seed contrasts; six three-seed summaries |
| Verification plot | 30 core models; ten three-seed summaries; no calibration data |
| Held-out data | 38 models x 1,497 unique units; D/ASR/sign counts re-derived |
| P-values | 38 exact sign-test tails and all 150 Holm fractions match saved results |
| Global caption | All 38 ASRs = 100%; all 38 observed hypotheses reject after Holm |
| Table | Six rows, 18 model manifests checked; WM retained agrees with training metadata |
| P-value aggregation | Maximum exact adjusted fraction across seeds, rounded up; no averaging |
| Error bars | Sample SD across three paired training-seed differences; never called CIs |
| Figure formats | Vector PDF/SVG, embedded fonts/editable text, 300 dpi PNG; no PDF/SVG rasters |
| Layout | Every visible text bounding box fits the canvas |
| Experimental execution | No model training or new evaluation predictions |

## Utility contrasts plotted (percentage points; sample SD)

"""
    for _, row in utility_summary.iterrows():
        validation += (
            f"- {NAMES[row.corpus]}, {NAMES[row.method]}: "
            f"{row['mean']:+.6f} +/- {row['std']:.6f} pp (n=3).\n"
        )
    validation += "\n## Verification effects plotted (three-seed mean; sample SD)\n\n"
    for _, row in effect_summary.iterrows():
        validation += (
            f"- {row.corpus}/{row.policy}: {row['mean']:.9f} +/- {row['std']:.9f} (n=3).\n"
        )
    (out / "VALIDATION.md").write_text(validation, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "checks": len(CHECKS),
                "directory": str(out),
                "counts": report["counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
