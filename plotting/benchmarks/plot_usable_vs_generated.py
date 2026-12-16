#!/usr/bin/env python3
"""Plot generated vs usable surface rates per method."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "benchmarks"
DATASETS = (
    ("PINDER", "chains", SCRIPTS_DIR / "cc_sweep_output", None, "cc_threshold_sweep.csv"),
    (
        "MaSIF-Ligand",
        "proteins",
        SCRIPTS_DIR / "cc_sweep_output_masif_ligand",
        "pdb_atom_components.csv",
        "cc_threshold_sweep_outer.csv",
    ),
)
METHODS = (
    ("algo2", "Alpha Complex", "#E41A1C"),
    ("msms_ext", "MSMS", "#6A3D9A"),
    ("edtsurf_0.3", "EDTsurf gs=0.3", "#9ECAE1"),
    ("edtsurf_0.4", "EDTsurf gs=0.4", "#4292C6"),
    ("edtsurf_0.5", "EDTsurf gs=0.5", "#08519C"),
    ("nanoshaper_0.3", "NanoShaper gs=0.3", "#A1D99B"),
    ("nanoshaper_0.4", "NanoShaper gs=0.4", "#41AB5D"),
    ("nanoshaper_0.5", "NanoShaper gs=0.5", "#238B45"),
    ("nanoshaper_0.6", "NanoShaper gs=0.6", "#005A32"),
)


def is_usable(sizes, threshold_pct):
    if not isinstance(sizes, str) or not sizes.strip():
        return False
    faces = np.array([int(size) for size in sizes.split(";")])
    cutoff = int(threshold_pct / 100.0 * int(faces.max()))
    return int(np.sum(faces >= cutoff)) <= 1


def percent_ticks(floor):
    candidates = (0.6, 0.7, 0.8, 0.9, 0.93, 0.95, 0.97, 0.99, 1.0)
    return [tick for tick in candidates if tick >= floor]


def style_percent_log_axis(axis, floor):
    axis.set_major_locator(FixedLocator(percent_ticks(floor)))
    axis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_minor_locator(NullLocator())


def format_rate(value):
    return f"{value:.2%}" if 0.999 < value < 1 else f"{value:.1%}"


def orphan_sides(directory):
    components = pd.read_csv(directory / "pdb_atom_components.csv")
    empty = components.loc[
        components["error"].fillna("").str.contains("empty", case=False), "pdb_name"
    ]
    partner = {"_L.pdb": "_R.pdb", "_R.pdb": "_L.pdb"}
    return {
        name[: -len(suffix)] + other
        for name in empty
        for suffix, other in partner.items()
        if name.endswith(suffix)
    }


def apply_wire_connectivity(raw, directory):
    path = directory / "algo2_wire_cc_sizes.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; build it before plotting wires")
    wired = pd.read_csv(path).set_index("pdb_name")["algo2_wire_cc_sizes"]
    raw = raw.copy()
    raw["algo2_cc_sizes"] = raw["pdb_name"].map(wired).fillna(raw["algo2_cc_sizes"])
    return raw


def rates(
    directory,
    filter_csv,
    threshold_pct,
    drop_orphans=False,
    wires=False,
    sweep_csv="cc_threshold_sweep.csv",
):
    raw = pd.read_csv(directory / sweep_csv)
    if wires and (directory / "algo2_wire_cc_sizes.csv").exists():
        raw = apply_wire_connectivity(raw, directory)
    if filter_csv is not None:
        components = pd.read_csv(directory / filter_csv)
        connected = set(components.loc[components["n_components"] == 1, "pdb_name"])
        raw = raw[raw["pdb_name"].isin(connected)]
    if drop_orphans:
        raw = raw[~raw["pdb_name"].isin(orphan_sides(directory))]

    attempted = len(raw)
    points = {}
    for stem, *_ in METHODS:
        produced = raw[raw[f"{stem}_status"] == "ok"]
        usable = produced[f"{stem}_cc_sizes"].map(
            lambda sizes: is_usable(sizes, threshold_pct)
        )
        points[stem] = (len(produced) / attempted, int(usable.sum()) / attempted)
    return points, attempted


def plot(threshold_pct, output, drop_orphans=False, wires=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (dataset, unit, directory, filter_csv, sweep_csv) in zip(axes, DATASETS):
        points, attempted = rates(
            directory, filter_csv, threshold_pct, drop_orphans, wires, sweep_csv
        )
        x_floor = max(0.0, min(points[stem][0] for stem, *_ in METHODS) - 0.01)
        y_floor = max(0.0, min(points[stem][1] for stem, *_ in METHODS) - 0.05)
        floor = min(x_floor, y_floor)
        ax.plot([floor, 1.0], [floor, 1.0], linestyle="--", color="0.75", linewidth=1)

        for stem, label, color in METHODS:
            generated, usable = points[stem]
            if wires and stem == "algo2":
                label += " + wires"
            ax.scatter(generated, usable, s=70, color=color, zorder=3)
            ax.annotate(
                label,
                (generated, usable),
                textcoords="offset points",
                xytext=(-8, 6),
                ha="right",
                fontsize=7,
                color=color,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_floor, 1.0 + (1.0 - x_floor) * 0.10)
        ax.set_ylim(y_floor, 1.0 + (1.0 - y_floor) * 0.10)
        ax.set_xlabel("Surfaces generated")
        ax.set_ylabel("Usable surfaces")
        style_percent_log_axis(ax.xaxis, x_floor)
        style_percent_log_axis(ax.yaxis, y_floor)
        ax.set_title(f"{dataset} ({attempted} {unit})", fontsize=13, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.15)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle(
        f"Usable surfaces per method ({threshold_pct}% fragmentation tolerance)",
        fontsize=15,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.86, wspace=0.25)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--threshold-pct",
        type=int,
        default=1,
        help="component size tolerance, as a percentage of the largest component",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--drop-orphan-sides",
        action="store_true",
        help="drop sides whose partner parsed as an empty atom array",
    )
    parser.add_argument(
        "--wires",
        action="store_true",
        help="count wire edges as connections when scoring the alpha complex",
    )
    args = parser.parse_args()

    output = args.output
    if output is None:
        stem = "usable_vs_generated"
        if args.drop_orphan_sides:
            stem += "_no_orphan_sides"
        if args.wires:
            stem += "_wires"
        output = FIG_DIR / stem

    for dataset, unit, directory, filter_csv, sweep_csv in DATASETS:
        points, attempted = rates(
            directory,
            filter_csv,
            args.threshold_pct,
            args.drop_orphan_sides,
            args.wires,
            sweep_csv,
        )
        print(f"{dataset} ({attempted} {unit})")
        for stem, label, _color in METHODS:
            generated, usable = points[stem]
            print(f"  {label:20s} generated {generated:7.2%}  usable {usable:7.2%}")
    print(plot(args.threshold_pct, output, args.drop_orphan_sides, args.wires))


if __name__ == "__main__":
    main()
