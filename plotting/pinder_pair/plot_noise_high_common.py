import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from common_systems import FIG_DIR, SEEDS, SETTINGS, TASK_DIR, common_ids, read_results

NOISE_DIR = TASK_DIR / "per_system_results_noise_repaired"
NOISE_01310_DIR = TASK_DIR / "per_system_results_noise_01310"
TUFT_DIR = TASK_DIR / "per_system_results_alpha_tuft_repaired"
TUFT_APPLIED_DIR = TASK_DIR / "per_system_results_alpha_tuft_applied"
TUFT_APPLIED_SEEDS = (2024, 2025, 2026)
WIRE_WIDTH_DIR = TASK_DIR / "per_system_results_alpha_wire_width"
WIRE_BEST_DIR = TASK_DIR / "per_system_results_posttrain"
ALL_TUFTED_DIR = TASK_DIR / "per_system_results_all_tufted_best"
NOISE_TUFTED_DIR = TASK_DIR / "per_system_results_noise_tufted"
GRAPH_ONLY_DIR = TASK_DIR / "per_system_results_noise_graphonly"
CHECKPOINT = "last"
Y_TICK_STEP = 0.005
Y_SPAN = 0.020
NOISE_LEVELS = (0.1, 0.3, 0.5, 0.75, 1.0)


def ckpt_label(last_is_provided):
    if CHECKPOINT == "last" and last_is_provided:
        return "provided"
    return CHECKPOINT


def result_path(condition, seed, setting):
    if condition == "none":
        return TUFT_DIR / f"alpha_tuft_s{seed}_{ckpt_label(True)}_{setting}.csv"
    if condition == "tuft_applied":
        return (
            TUFT_APPLIED_DIR
            / f"alpha_tuft_applied_s{seed}_{ckpt_label(False)}_{setting}.csv"
        )
    if condition == "wire":
        return (
            WIRE_WIDTH_DIR
            / f"alpha_wire_width_s{seed}_{ckpt_label(False)}_{setting}.csv"
        )
    if condition == "wire_best":
        return WIRE_BEST_DIR / f"alpha_wire_width_s{seed}_best_{setting}.csv"
    if condition.startswith("tuftbest_sigma_"):
        sigma = condition.removeprefix("tuftbest_sigma_")
        return (
            ALL_TUFTED_DIR
            / f"joint_mesh_g{sigma}_m{sigma}_s{seed}_provided_{setting}.csv"
        )
    if condition.startswith("graph_sigma_"):
        sigma = condition.removeprefix("graph_sigma_")
        return (
            GRAPH_ONLY_DIR
            / f"independent_g{sigma}_m0_tuft_s{seed}_{ckpt_label(False)}_{setting}.csv"
        )
    if condition.startswith("tufted_sigma_"):
        sigma = condition.removeprefix("tufted_sigma_")
        return (
            NOISE_TUFTED_DIR
            / f"joint_mesh_g{sigma}_m{sigma}_s{seed}_{ckpt_label(True)}_{setting}.csv"
        )
    sigma = condition.removeprefix("sigma_")
    noise_dir = NOISE_01310_DIR if sigma in {"0.1", "0.3", "1.0"} else NOISE_DIR
    return (
        noise_dir
        / f"joint_mesh_g{sigma}_m{sigma}_s{seed}_{ckpt_label(True)}_{setting}.csv"
    )


def summarize():
    rows = []
    for setting in SETTINGS:
        print(f"{setting}: {len(common_ids(setting))} common systems")
        conditions = (
            "none",
            *(f"sigma_{level}" for level in NOISE_LEVELS),
            *(f"tufted_sigma_{level}" for level in NOISE_LEVELS),
            *(f"graph_sigma_{level}" for level in NOISE_LEVELS),
            *(f"tuftbest_sigma_{level}" for level in NOISE_LEVELS),
        )
        runs = [(condition, seed) for condition in conditions for seed in SEEDS]
        runs += [
            (condition, seed)
            for condition in ("tuft_applied", "wire", "wire_best")
            for seed in TUFT_APPLIED_SEEDS
        ]
        for condition, seed in runs:
            path = result_path(condition, seed, setting)
            if not path.exists():
                print(f"  missing {path.name}, excluded from {condition}")
                continue
            values = read_results(path, setting)
            for subset, selected in (
                ("all", values),
                ("homo", values[values["is_homodimer"]]),
                ("hetero", values[~values["is_homodimer"]]),
            ):
                rows.append(
                    {
                        "condition": condition,
                        "setting": setting,
                        "subset": subset,
                        "seed": seed,
                        "auroc": selected["auroc"].mean(),
                        "n_systems": len(selected),
                    }
                )

    per_run = pd.DataFrame(rows)
    summary = per_run.groupby(["condition", "setting", "subset"], as_index=False).agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        n_seeds=("seed", "nunique"),
        n_systems=("n_systems", "min"),
    )
    return per_run, summary


def plot(
    summary,
    include_legend=True,
    output_name="noise_high_common_only_std",
    tufted_baseline=False,
    tufted_test=False,
    wire_baseline=False,
    tufted_best=False,
):
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6))
    noised = [("sigma_", "Noised", "#E66101", 0.0)]
    if tufted_best:
        noised = [("tuftbest_sigma_", "Noised (tufted test, best)", "#E66101", 0.0)]
    if tufted_test:
        noised = [
            ("sigma_", "Noised, untufted test meshes", "#E66101", -0.012),
            ("tufted_sigma_", "Noised, tufted test meshes", "#7B3294", 0.012),
        ]
    baselines = [("none", "Baseline", "#444444", "#777777")]
    if tufted_baseline:
        baselines = [
            ("none", f"Baseline, no tufting ({len(SEEDS)} seeds)", "#444444", "#777777"),
            ("tuft_applied", f"Baseline, real tufting ({len(TUFT_APPLIED_SEEDS)} seeds)", "#2166AC", "#2166AC"),
        ]
    if wire_baseline:
        baselines = [
            (
                "wire_best",
                f"Baseline: tufting + linking edges ({len(TUFT_APPLIED_SEEDS)} seeds)",
                "#2166AC",
                "#2166AC",
            )
        ]

    for ax, setting in zip(axes, SETTINGS):
        panel = summary[
            (summary["setting"] == setting) & (summary["subset"] == "all")
        ].set_index("condition")
        bands = []
        for condition, label, color, band_color in baselines:
            baseline = panel.loc[condition]
            ax.axhline(baseline.auroc_mean, color=color, linewidth=1.4, label=label)
            ax.axhspan(
                baseline.auroc_mean - baseline.auroc_std,
                baseline.auroc_mean + baseline.auroc_std,
                color=band_color,
                alpha=0.12,
            )
            bands += [baseline.auroc_mean - baseline.auroc_std, baseline.auroc_mean + baseline.auroc_std]

        y_values = [bands]
        for prefix, label, color, offset in noised:
            points = panel.loc[[f"{prefix}{level}" for level in NOISE_LEVELS]]
            ax.errorbar(
                np.array(NOISE_LEVELS) + offset,
                points["auroc_mean"],
                yerr=points["auroc_std"],
                color=color,
                marker="o",
                markersize=11 if offset == 0 else 8,
                linewidth=1.7,
                capsize=4,
                label=label,
            )
            y_values += [
                points["auroc_mean"].to_numpy() - points["auroc_std"].to_numpy(),
                points["auroc_mean"].to_numpy() + points["auroc_std"].to_numpy(),
            ]
        y_values = np.concatenate(y_values)
        ymin = np.floor(y_values.min() / Y_TICK_STEP) * Y_TICK_STEP
        ymax = np.ceil(y_values.max() / Y_TICK_STEP) * Y_TICK_STEP
        missing_steps = max(
            0,
            round((Y_SPAN - (ymax - ymin)) / Y_TICK_STEP),
        )
        ymin -= (missing_steps // 2) * Y_TICK_STEP
        ymax += (missing_steps - missing_steps // 2) * Y_TICK_STEP
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(0.04, 1.06)
        ax.set_xticks(NOISE_LEVELS)
        ax.set_xlabel("Noise level")
        ax.set_title(setting.upper())
        ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
        ax.grid(axis="y", linestyle="--", alpha=0.2)

    axes[0].set_ylabel("Mean per-system AUROC")
    if include_legend:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            frameon=False,
            bbox_to_anchor=(0.5, 0.015),
        )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.31, top=0.88, wspace=0.25)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / output_name
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def plot_complex_type_panels(summary, tufted_baseline=False):
    """With tufted_baseline, the real-tufting baseline is drawn next to the untufted one."""
    name = "noise_high_common_homo_hetero_panels"
    if tufted_baseline:
        name += "_tufted_baseline"
    output_dir = FIG_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    noised_color = "#E66101"

    baselines = [("none", "Baseline", "#444444", "#777777")]
    if tufted_baseline:
        baselines = [
            ("none", f"Baseline, no tufting ({len(SEEDS)} seeds)", "#444444", "#777777"),
            (
                "tuft_applied",
                f"Baseline, real tufting ({len(TUFT_APPLIED_SEEDS)} seeds)",
                "#2166AC",
                "#2166AC",
            ),
        ]

    for setting in SETTINGS:
        for subset in ("homo", "hetero"):
            panel = summary[
                (summary["setting"] == setting) & (summary["subset"] == subset)
            ].set_index("condition")
            points = panel.loc[[f"sigma_{level}" for level in NOISE_LEVELS]]

            fig, ax = plt.subplots(figsize=(5.4, 4.5))
            drawn = []
            for condition, label, color, band_color in baselines:
                row = panel.loc[condition]
                drawn.append(row)
                ax.axhline(row.auroc_mean, color=color, linewidth=1.4, label=label)
                ax.axhspan(
                    row.auroc_mean - row.auroc_std,
                    row.auroc_mean + row.auroc_std,
                    color=band_color,
                    alpha=0.12,
                )
            ax.errorbar(
                NOISE_LEVELS,
                points["auroc_mean"],
                yerr=points["auroc_std"],
                color=noised_color,
                marker="o",
                markersize=11,
                linewidth=1.7,
                capsize=4,
                label="Noised",
            )

            y_values = np.concatenate(
                [
                    [row.auroc_mean - row.auroc_std for row in drawn],
                    [row.auroc_mean + row.auroc_std for row in drawn],
                    points["auroc_mean"].to_numpy() - points["auroc_std"].to_numpy(),
                    points["auroc_mean"].to_numpy() + points["auroc_std"].to_numpy(),
                ]
            )
            ymin = np.floor(y_values.min() / Y_TICK_STEP) * Y_TICK_STEP
            ymax = np.ceil(y_values.max() / Y_TICK_STEP) * Y_TICK_STEP
            missing_steps = max(0, round((Y_SPAN - (ymax - ymin)) / Y_TICK_STEP))
            ymin -= (missing_steps // 2) * Y_TICK_STEP
            ymax += (missing_steps - missing_steps // 2) * Y_TICK_STEP
            ymin -= Y_TICK_STEP
            ymax += Y_TICK_STEP

            ax.set_xlim(0.04, 1.06)
            ax.set_ylim(ymin, ymax)
            ax.set_xticks(NOISE_LEVELS)
            ax.set_xlabel("Noise level", fontsize=14)
            ax.set_ylabel("Mean per-system AUROC", fontsize=14)
            ax.set_title(
                f"PINDER {setting.upper()} {subset.capitalize()}",
                fontsize=17,
                fontweight="bold",
            )
            ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.tick_params(axis="both", labelsize=12)
            ax.grid(axis="y", linestyle="--", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower left", frameon=False, fontsize=11)
            fig.tight_layout(pad=0.3)

            output = output_dir / f"noise_high_{setting}_{subset}"
            fig.savefig(output.with_suffix(".png"), dpi=250, bbox_inches="tight")
            fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)

    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        choices=("last", "best"),
        default="last",
        help="which checkpoint's dumps to read for every condition",
    )
    CHECKPOINT = parser.parse_args().checkpoint
    per_run, summary = summarize()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(FIG_DIR / "noise_high_common_only_per_run.csv", index=False)
    summary.to_csv(FIG_DIR / "noise_high_common_only_summary.csv", index=False)
    output = plot(summary)
    output_nolegend = plot(
        summary,
        include_legend=False,
        output_name="noise_high_common_only_std_nolegend",
    )
    output_tufted = plot(
        summary,
        output_name="noise_high_common_only_std_tufted_baseline",
        tufted_baseline=True,
    )
    output_tufted_test = plot(
        summary,
        output_name="noise_high_common_only_std_tufted_test",
        tufted_baseline=True,
        tufted_test=True,
    )
    output_wire = plot(
        summary,
        output_name="noise_high_common_only_std_wire_best_baseline",
        wire_baseline=True,
    )
    output_tufted_best = plot(
        summary,
        output_name="noise_high_common_only_std_tufted_best",
        wire_baseline=True,
        tufted_best=True,
    )
    output_dir = plot_complex_type_panels(summary)
    output_dir_tufted = plot_complex_type_panels(summary, tufted_baseline=True)
    print(summary.to_string(index=False))
    print(f"Saved {output}.png and {output}.pdf")
    print(f"Saved {output_nolegend}.png and {output_nolegend}.pdf")
    print(f"Saved {output_tufted}.png and {output_tufted}.pdf")
    print(f"Saved {output_tufted_test}.png and {output_tufted_test}.pdf")
    print(f"Saved {output_wire}.png and {output_wire}.pdf")
    print(f"Saved {output_tufted_best}.png and {output_tufted_best}.pdf")
    print(f"Saved homo/hetero panels in {output_dir}")
    print(f"Saved homo/hetero panels with the tufted baseline in {output_dir_tufted}")
