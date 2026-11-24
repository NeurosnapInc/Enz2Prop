"""Render the benchmark and ablation figures from audited aggregate scores."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs"
COHORTS = ["Validation", "Random test", "OOD40", "OOD60", "OOD80", "OOD99"]
ENDPOINTS = {"km": r"$K_m$", "kcat": r"$k_{cat}$", "kcat_over_km": r"Measured $k_{cat}/K_m$"}
REFERENCE = "ESM2-650M / CheMeleon"
GRID = [
    f"{protein} / {molecule}"
    for protein in ("ESM2-650M", "ESMC-600M", "ProstT5")
    for molecule in ("CheMeleon", "KERMT", "Mole-BERT")
]
MODELS = {
    "encoder": GRID
    + [f"{p} / CheMeleon" for p in ("ESM2-150M", "ESM2-3B", "ESMC-300M", "ESMC-6B")],
    "architecture": [
        "Enz2Prop ×3",
        "Uniform attention",
        "Tied private exchanges",
        "Zero global skips",
    ],
}
TITLES = {
    "encoder": "Frozen encoder comparisons",
    "architecture": "Shared-first architecture ablations",
}


BASELINES = ["OmniESI ×10", "CataPro ×10", "UniKP ×1", "CatPred ×10", "DLKcat ×1"]
TEST_METRICS = {
    "r2": "R² ↑",
    "spearman": "Spearman ρ ↑",
    "rmse": "RMSE ↓",
    "mae": "MAE ↓",
}
INK = "#1b3441"
TEAL = "#00776d"


def quiet_axes(ax, grid):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, labelsize=9)
    ax.grid(axis=grid, color="#e4e9eb", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_test(records):
    """Tabulate absolute scores, keeping CatPred and its matched reference together."""
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    fig.subplots_adjust(left=0.032, right=0.975, top=0.965, bottom=0.035)
    ax.set_xlim(0, 1)
    ax.set_axis_off()
    ax.text(0, 0, "Random holdout", va="top", fontsize=20, weight="bold", color=INK)
    columns = (0.37, 0.50, 0.72, 0.86, 1.0)
    ax.text(0, 1.9, "Model", va="center", weight="bold", color=INK)
    for x, header in zip(columns, ["n", *TEST_METRICS.values()], strict=True):
        ax.text(x, 1.9, header, va="center", ha="right", weight="bold", color=INK)
    ax.axhline(2.4, color=INK, lw=0.9)

    y = 3.2
    for endpoint, title in ENDPOINTS.items():
        rows = {r["baseline"]: r for r in records if r["endpoint"] == endpoint}
        ax.text(0, y, title, va="center", fontsize=13, color=INK, weight="bold")
        y += 1
        full = [rows[b] for b in BASELINES if b in rows and b != "CatPred ×10"]
        groups = [full]
        if "CatPred ×10" in rows:
            groups.append([rows["CatPred ×10"]])
        for group_index, group in enumerate(groups):
            reference = group[0]
            ref_fields = ["enz2prop_" + metric for metric in TEST_METRICS]
            for r in group[1:]:
                if any(r[k] != reference[k] for k in ["n", *ref_fields]):
                    raise ValueError(f"Reference scores differ on the {endpoint} full holdout")
            ref_label = "Enz2Prop ×3"
            if group_index:
                y += 0.32
                ref_label += " (CatPred rows)"
            entries = [(ref_label, reference, "enz2prop_")]
            entries.extend((r["baseline"], r, "") for r in group)
            for model, row, prefix in entries:
                color = TEAL if prefix else INK
                ax.text(0, y, model, va="center", color=color)
                values = [f"{int(row['n']):,}"]
                values.extend(f"{float(row[prefix + metric]):.3f}" for metric in TEST_METRICS)
                for x, value in zip(columns, values, strict=True):
                    ax.text(x, y, value, va="center", ha="right", color=color)
                y += 1
        ax.axhline(y - 0.4, color="#cbd5d8", lw=0.7)
        y += 0.35

    ax.text(
        0,
        y,
        "RMSE and MAE use log₁₀ units.",
        va="center",
        fontsize=9,
        color=INK,
    )
    ax.set_ylim(y + 0.6, 0)
    save(fig, "benchmark-test")


def plot_ood(measurements):
    """Draw one absolute MAE series per model on each endpoint's nested OOD cohorts."""
    cohorts = COHORTS[2:]
    series = {
        "Enz2Prop ×3": (TEAL, "o"),
        "OmniESI ×10": ("#7d608f", "s"),
        "CataPro ×10": ("#c76827", "^"),
        "UniKP ×1": ("#417aa5", "D"),
        "CatPred ×10": ("#b54e70", "v"),
        "DLKcat ×1": ("#625f52", "P"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.25, wspace=0.26)
    fig.suptitle(
        "Error on out-of-distribution test sets",
        x=0.03,
        y=0.985,
        ha="left",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    fig.text(0.03, 0.858, "Mean absolute error in log₁₀ units. Lower is better.", color=INK)
    handles = {}
    for ax, (ep, title) in zip(axes, ENDPOINTS.items(), strict=True):
        data = {
            (r["model"], r["cohort"]): r
            for r in measurements
            if r["comparison"] == "benchmark" and r["endpoint"] == ep and r["cohort"] in cohorts
        }
        refs = {c: data["UniKP ×1", c] for c in cohorts}
        quiet_axes(ax, "y")
        ax.set_title(title, color=INK)
        for model, (color, marker) in series.items():
            ref = model == "Enz2Prop ×3"
            if not ref and (model, cohorts[0]) not in data:
                continue
            obs = [refs[c] if ref else data[model, c] for c in cohorts]
            for c, r in zip(cohorts, obs, strict=True):
                if r["n"] != refs[c]["n"] or not np.isclose(
                    float(r["reference_mae"]), float(refs[c]["reference_mae"]), atol=1e-8, rtol=0
                ):
                    raise ValueError("OOD rows require a separate matched reference curve")
            values = [float(r["reference_mae" if ref else "mae"]) for r in obs]
            (line,) = ax.plot(
                range(4),
                values,
                color=color,
                marker=marker,
                lw=2.6 if ref else 1.35,
                ms=6 if ref else 5,
                mfc=color if ref else "white",
                label=model,
                zorder=5 if ref else 2,
            )
            handles[model] = line
        ax.set_xticks(range(4), [f"{c}\n(n={refs[c]['n']})" for c in cohorts])
        ax.margins(x=0.09, y=0.18)
    axes[0].set_ylabel("MAE (log₁₀)", color=INK)
    fig.legend(
        [handles[n] for n in series],
        list(series),
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.014),
        frameon=False,
    )
    save(fig, "benchmark-ood-mae")


def save(fig, name):
    fig.savefig(DOCS / "figures" / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def column_scales(rows):
    scores = defaultdict(list)
    for row in rows:
        if row["comparison"] in MODELS:
            scores[row["endpoint"], row["cohort"]].extend(
                round(float(row[key]), 3) for key in ("mae", "reference_mae")
            )
    return {key: Normalize(min(values), max(values)) for key, values in scores.items()}


def render(group, models, rows, scales):
    observations = {
        (r["model"], r["endpoint"], r["cohort"]): float(r["mae"])
        for r in rows
        if r["comparison"] == group
    }
    if group == "architecture":
        for r in rows:
            if r["comparison"] == group and r["model"] == "Uniform attention":
                observations["Enz2Prop ×3", r["endpoint"], r["cohort"]] = float(r["reference_mae"])
    cmap = LinearSegmentedColormap.from_list("absolute_mae", ["#07594e", "#8dccbe", "#f4f6f5"])
    cmap.set_bad("#e6e7e8")
    fig, panels = plt.subplots(1, 3, figsize=(16, 2.05 + 0.48 * len(models)), sharey=True)
    fig.subplots_adjust(
        left=0.17,
        right=0.99,
        top=1 - 0.95 / fig.get_figheight(),
        bottom=0.65 / fig.get_figheight(),
        wspace=0.09,
    )
    fig.text(0.018, 1 - 0.08 / fig.get_figheight(), TITLES[group], size=17, weight="bold", va="top")
    fig.text(
        0.018,
        1 - 0.45 / fig.get_figheight(),
        "Absolute MAE (log₁₀). Each column spans its observed range across both figures.",
        size=11,
    )
    legend = fig.add_axes([0.802, 1 - 0.47 / fig.get_figheight(), 0.13, 0.12 / fig.get_figheight()])
    legend.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
    legend.set_axis_off()
    for x, label, align in [(0, "Lower MAE", "left"), (1, "Higher MAE", "right")]:
        legend.text(x, 1.3, label, transform=legend.transAxes, ha=align, va="bottom", fontsize=9)

    for ax, (ep, title) in zip(panels, ENDPOINTS.items(), strict=True):
        values = np.array(
            [[observations.get((model, ep, c), np.nan) for c in COHORTS] for model in models]
        )
        shades = np.column_stack(
            [scales[ep, cohort](values[:, col].round(3)) for col, cohort in enumerate(COHORTS)]
        )
        colors = cmap(shades)
        ax.imshow(colors, aspect="auto", interpolation="nearest")
        rgb = colors[:, :, :3]
        linear_rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = linear_rgb @ [0.2126, 0.7152, 0.0722]
        ax.set(
            title=title,
            xticks=range(6),
            xticklabels=["Val", "Random", "OOD40", "OOD60", "OOD80", "OOD99"],
            yticks=range(len(models)),
            yticklabels=models,
        )
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.spines[:].set_visible(False)
        for (y, x), value in np.ndenumerate(values):
            label = "—" if np.isnan(value) else f"{value:.3f}"
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if luminance[y, x] < 0.179 else "black",
            )
        if group == "encoder":
            ax.axhline(8.5, color="#303638", linewidth=1)
    foot = {
        "encoder": "The first nine rows cross protein and molecular encoders. The final four vary protein size with CheMeleon fixed.",
        "architecture": "All variants and the reference use identical endpoint memberships and three seeds (0, 10, 20).",
    }
    fig.text(0.018, 0.08 / fig.get_figheight(), foot[group], size=10)
    fig.savefig(DOCS / "figures" / f"{group}-mae.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "enz2prop"})
    with (DOCS / "results/matched-mae.csv").open() as stream:
        measurements = list(csv.DictReader(stream))
    with (DOCS / "results/random-test.csv").open() as stream:
        plot_test(list(csv.DictReader(stream)))
    plot_ood(measurements)
    scales = column_scales(measurements)
    for group, models in MODELS.items():
        render(group, models, measurements, scales)
