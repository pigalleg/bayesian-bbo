"""Run Steps 1-4 of the Space-Partitioning Local BO single-function walkthrough.

Extracted from ``notebooks/week_6/05_space_partitioning_single_function.ipynb``:
1. Load observations for one function up to ``--week``.
2. Partition the space with K-Means + SVM and fit the local GP.
3. Print local GP diagnostics and the ARD-shaped trust-region box.
4. Plot the learned SVM good region and trust-region box (2D or x1/x2 slice).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bayesian_bbo import CONFIG, FUNCTION_SPECS
from bayesian_bbo.data import load_observations
from bayesian_bbo.space_partitioning import (
    SpacePartitioningConfig,
    SpacePartitioningOptimizer,
    rank_gaussian_transform,
)
from bayesian_bbo.submission import format_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Path to the data directory containing function_1..function_8.",
    )
    parser.add_argument("--week", type=int, default=6, help="Load observations up to this week.")
    parser.add_argument(
        "--function-id",
        type=int,
        default=3,
        choices=sorted(FUNCTION_SPECS),
        help="Target function ID (1..8).",
    )
    parser.add_argument("--min-region-points", type=int, default=4, help="Minimum points per cluster.")
    parser.add_argument("--max-depth", type=int, default=3, help="Maximum recursive K-Means + SVM depth.")
    parser.add_argument("--trust-length", type=float, default=0.40, help="Base trust-region box side length.")
    parser.add_argument("--candidates", type=int, default=2048, help="Sobol candidates inside the trust region.")
    parser.add_argument(
        "--no-rank-transform",
        action="store_true",
        help="Fit the local GP on raw outputs instead of rank-Gaussian scores.",
    )
    parser.add_argument(
        "--acquisition",
        choices=("thompson", "ei"),
        default="thompson",
        help="Local acquisition rule.",
    )
    parser.add_argument("--local-xi", type=float, default=0.0, help="EI margin (used when --acquisition ei).")
    parser.add_argument(
        "--svm-kernel",
        choices=("rbf", "linear", "poly"),
        default="rbf",
        help="SVM kernel for region boundaries.",
    )
    parser.add_argument("--grid-n", type=int, default=120, help="Grid resolution per axis for Step 4 plot.")
    parser.add_argument("--save-plot", type=Path, default=None, help="Optional path to save the Step 4 figure.")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    if not (data_root / "function_1").is_dir():
        raise FileNotFoundError(f"Could not find function_1 under data directory: {data_root}")

    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # ------------------------------------------------------------------
    # Step 1. Choose one function & load observations
    # ------------------------------------------------------------------
    observations = load_observations(data_root, args.function_id, up_to_week=args.week)
    summary = pd.Series({
        "function_id": args.function_id,
        "dimension": observations.dimension,
        "observations_through_week": args.week,
        "n_points": len(observations.outputs),
        "min_y": float(np.min(observations.outputs)),
        "median_y": float(np.median(observations.outputs)),
        "best_y": observations.best_output,
        "std_y": float(np.std(observations.outputs)),
        "best_input": format_submission(observations.best_input),
    })
    print("=== Step 1: Function summary ===")
    print(summary.to_frame(name="value"))

    # ------------------------------------------------------------------
    # Step 2. Partition the search space (K-Means + SVM) & fit local GP
    # ------------------------------------------------------------------
    
    sp_config = SpacePartitioningConfig(
        min_region_points=args.min_region_points,
        max_depth=args.max_depth,
        trust_length=args.trust_length,
        candidates=args.candidates,
        acquisition=args.acquisition,
        xi=args.local_xi,
        use_rank_transform=not args.no_rank_transform,
        svm_kernel=args.svm_kernel,
        length_cap=CONFIG["length_caps"][args.function_id],
        seed=CONFIG["random_state"],
    )
    sp_result = SpacePartitioningOptimizer(sp_config).suggest(observations)
    partition = sp_result.partition

    print("\n=== Step 2: Space partition & active observations ===")
    if partition.splits:
        split_df = pd.DataFrame([
            {
                "depth": s.depth,
                "good_count": s.good_count,
                "bad_count": s.bad_count,
                "good_mean_y": s.good_mean,
                "bad_mean_y": s.bad_mean,
                "mean_gap": s.good_mean - s.bad_mean,
            }
            for s in partition.splits
        ])
        print(
            f"Completed {len(partition.splits)} K-Means + SVM split(s); "
            f"{len(partition.active_indices)}/{len(observations.outputs)} points kept in the promising leaf:"
        )
        print(split_df.round(6).to_string(index=False))
    else:
        print(
            f"No split performed (all {len(observations.outputs)} points kept). "
            f"Either fewer than 2 * min_region_points ({2 * args.min_region_points}) points exist "
            "or K-Means produced a cluster smaller than min_region_points."
        )

    active_mask = np.zeros(len(observations.outputs), dtype=bool)
    active_mask[partition.active_indices] = True
    obs_table = pd.DataFrame({
        "obs_idx": np.arange(len(observations.outputs)),
        "week": observations.weeks,
        "in_active_leaf": active_mask,
        "raw_y": observations.outputs,
        "rank_gaussian_y": rank_gaussian_transform(observations.outputs),
        "coords": [format_submission(x) for x in observations.inputs],
    }).sort_values("raw_y", ascending=False)
    print("\nTop 10 observations (showing which points feed the local GP):")
    print(obs_table.head(10).round(6).to_string(index=False))

    # ------------------------------------------------------------------
    # Step 3. Inspect the local GP & ARD-shaped trust-region box
    # ------------------------------------------------------------------
    print("\n=== Step 3: Local GP & trust-region box ===")
    print("Fitted local GP kernel:")
    print(" ", sp_result.local_gp.kernel_)
    print(
        f"Target space: {sp_result.target_space} | "
        f"local_mean={sp_result.local_mean:.4f}, local_std={sp_result.local_std:.4f}, "
        f"local_score ({args.acquisition})={sp_result.local_score:.4f}"
    )
    print(
        f"Sobol trust-region pool: {sp_result.candidate_pool_in_region}/{sp_result.candidate_pool_total} "
        f"unused points passed the SVM good-region filter (filter active: {sp_result.used_region_filter})"
    )

    best_local_x = observations.inputs[partition.active_indices][
        int(np.argmax(observations.outputs[partition.active_indices]))
    ]
    tr_table = pd.DataFrame({
        "dim": [f"x{i + 1}" for i in range(observations.dimension)],
        "leaf_best": best_local_x,
        "trust_lower": sp_result.trust_lower,
        "trust_upper": sp_result.trust_upper,
        "box_width": sp_result.trust_upper - sp_result.trust_lower,
        "sp_candidate": sp_result.candidate,
        "delta_from_best": sp_result.candidate - best_local_x,
    })
    print(tr_table.round(6).to_string(index=False))
    print(f"\nProposed submission: {format_submission(sp_result.candidate)}")

    # ------------------------------------------------------------------
    # Step 4. Visualise the learned SVM partition and trust region
    # ------------------------------------------------------------------
    axis_grid = np.linspace(0.0, np.nextafter(1.0, 0.0), args.grid_n)
    gx1, gx2 = np.meshgrid(axis_grid, axis_grid)
    plane = np.tile(best_local_x, (gx1.size, 1))
    plane[:, 0] = gx1.ravel()
    plane[:, 1] = gx2.ravel()
    good_plane = partition.predict_good(plane).reshape(gx1.shape)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    ax.contourf(
        gx1,
        gx2,
        good_plane.astype(float),
        levels=[-0.5, 0.5, 1.5],
        colors=["#f2d7d5", "#d4efdf"],
        alpha=0.7,
    )
    if partition.splits:
        ax.contour(gx1, gx2, good_plane.astype(float), levels=[0.5], colors=["#1e8449"], linewidths=1.5)

    rect = Rectangle(
        (sp_result.trust_lower[0], sp_result.trust_lower[1]),
        sp_result.trust_upper[0] - sp_result.trust_lower[0],
        sp_result.trust_upper[1] - sp_result.trust_lower[1],
        fill=False,
        edgecolor="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label="Trust-region box",
    )
    ax.add_patch(rect)

    excluded = observations.inputs[~active_mask]
    included = observations.inputs[active_mask]
    if len(excluded):
        ax.scatter(excluded[:, 0], excluded[:, 1], c="gray", alpha=0.6, s=35, label="Excluded observations")
    ax.scatter(
        included[:, 0],
        included[:, 1],
        c="black",
        edgecolors="white",
        s=50,
        zorder=3,
        label="Active-leaf observations",
    )
    ax.scatter(
        observations.best_input[0],
        observations.best_input[1],
        c="gold",
        edgecolors="black",
        marker="*",
        s=180,
        zorder=4,
        label="Global incumbent",
    )
    ax.scatter(
        sp_result.candidate[0],
        sp_result.candidate[1],
        c="red",
        marker="v",
        s=100,
        zorder=5,
        label="Space-partitioning candidate",
    )

    slice_note = (
        "full 2D domain"
        if observations.dimension == 2
        else "x1/x2 slice at leaf best (markers projected)"
    )
    ax.set(
        title=f"Function {args.function_id}: SVM good region (green) & trust box ({slice_note})",
        xlabel="x1",
        ylabel="x2",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    if args.save_plot is not None:
        args.save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save_plot, dpi=150)
        print(f"\nSaved Step 4 plot to {args.save_plot}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
