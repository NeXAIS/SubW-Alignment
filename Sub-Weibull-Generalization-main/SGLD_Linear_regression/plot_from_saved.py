"""
Plot figures from saved experiment results.
- Use the absolute value of the generalization gap in all plots.
- plot_gen_vs_theta draws all n and theta values; each curve corresponds to one n.
"""
import argparse
import math
import os
import pickle

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Configure publication-style fonts and plotting parameters; math uses Computer Modern style.
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 22.4,
    "axes.titlesize": 25.2,
    "axes.labelsize": 22.4,
    "xtick.labelsize": 19.6,
    "ytick.labelsize": 19.6,
    "axes.linewidth": 1.2,
    "lines.linewidth": 3.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.7,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_saved_run(run_dir):
    """
    Load results.pkl and config.pkl from one run directory.
    run_dir: for example saved_results/20260307_124115/.
    Return: results, config.
    Generalization-gap values in results are converted to absolute values before plotting.
    """
    results_path = os.path.join(run_dir, "results.pkl")
    config_path = os.path.join(run_dir, "config.pkl")
    if not os.path.isfile(results_path):
        raise FileNotFoundError(f"Not found {results_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Not found {config_path}")

    with open(results_path, "rb") as f:
        results_raw = pickle.load(f)
    with open(config_path, "rb") as f:
        config = pickle.load(f)

    # Use absolute generalization gaps and normalize keys to (int, float) to avoid KeyError from NumPy scalars.
    def norm_key(k):
        n, t = k
        return (int(n), float(t))

    results = {}
    for key, v in results_raw.items():
        results[norm_key(key)] = {
            "gen_gap_mean": float(np.abs(v["gen_gap_mean"])),
            "gen_gap_std": v["gen_gap_std"],
            "train_risk_mean": v["train_risk_mean"],
            "test_risk_mean": v["test_risk_mean"],
            "param_error_mean": v["param_error_mean"],
            "all_gen_gaps": np.abs(v["all_gen_gaps"]) if "all_gen_gaps" in v else None,
        }
    return results, config


def plot_gen_vs_inv_sqrt_n(results, n_values, theta_list, title=None, save_path=None):
    """Generalization gap (|gap|) vs 1/sqrt(n); one curve per theta, scatter markers only."""
    plt.figure(figsize=(8, 6))
    x_vals = [1.0 / math.sqrt(n) for n in n_values]
    for theta in theta_list:
        y_vals = [np.abs(results[(int(n), float(theta))]["gen_gap_mean"]) for n in n_values]
        plt.plot(x_vals, y_vals, marker='o', markersize=6, linewidth=1.5, label=rf'$\theta={theta}$')
    plt.xlabel(r'$1/\sqrt{n}$', fontsize=12)
    plt.ylabel('Generalization gap', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_gen_vs_theta(results, theta_values, n_list, title=None, save_path=None):
    """Generalization gap (|gap|) vs theta; one curve per n, using all theta and n values with scatter markers only."""
    plt.figure(figsize=(8, 6))
    for n in n_list:
        y_vals = [np.abs(results[(int(n), float(theta))]["gen_gap_mean"]) for theta in theta_values]
        plt.plot(theta_values, y_vals, marker='o', markersize=6, linewidth=1.5, label=rf'$n={n}$')
    plt.xlabel(r'$\theta$', fontsize=12)
    plt.ylabel(r'|Generalization gap|', fontsize=12)
    plt.title(title if title is not None else r'|Generalization gap| vs $\theta$')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_gen_gap_vs_iteration(gen_gap_vs_iter_data, theta_values, title=None, save_path=None, max_iter=10000):
    """
    Generalization gap versus iteration number; one figure per lambda with 10 curves for different theta values.
    The x-axis is truncated at max_iter; default is 10000.
    gen_gap_vs_iter_data: {"n": n, "theta_curves": {theta: (iterations, gen_gap_mean)}}
    """
    theta_curves = gen_gap_vs_iter_data["theta_curves"]
    plt.figure(figsize=(8, 6))
    for theta in theta_values:
        if theta not in theta_curves:
            continue
        iters, gen_gap = theta_curves[theta]
        mask = iters <= max_iter
        iters_plot = iters[mask]
        gen_gap_plot = gen_gap[mask]
        plt.plot(iters_plot, gen_gap_plot, marker='o', markersize=3, linewidth=1.2, label=rf'$\theta={theta}$')
    plt.xlim(0, max_iter)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Generalization gap', fontsize=12)
    if title:
        plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def get_latest_run_dir(saved_results_root):
    """Find the latest run directory under saved_results by sorting directory names."""
    if not os.path.isdir(saved_results_root):
        return None
    subdirs = [d for d in os.listdir(saved_results_root)
               if os.path.isdir(os.path.join(saved_results_root, d))]
    if not subdirs:
        return None
    subdirs.sort()
    return os.path.join(saved_results_root, subdirs[-1])


def get_theta_dirs(run_dir):
    """
    Return (theta_dirs, is_multi_theta).
    - If theta_* or lambda_* subdirectories exist, return [(theta_val, theta_dir), ...] with is_multi_theta=True.
    - Otherwise, if results.pkl exists directly in run_dir, treat it as a single-theta run and return [(theta_val, run_dir)] with is_multi_theta=False.
    """
    subdirs = [d for d in os.listdir(run_dir)
               if os.path.isdir(os.path.join(run_dir, d)) and (d.startswith("theta_") or d.startswith("lambda_"))]
    if subdirs:
        parsed = []
        for d in subdirs:
            try:
                s = d.split("_", 1)[1]
                val = float(s) if "." in s else int(s)
                parsed.append((val, os.path.join(run_dir, d)))
            except (IndexError, ValueError):
                pass
        parsed.sort(key=lambda x: x[0])
        if parsed:
            return parsed, True
    # Legacy format: results.pkl is stored directly in run_dir.
    if os.path.isfile(os.path.join(run_dir, "results.pkl")):
        with open(os.path.join(run_dir, "config.pkl"), "rb") as f:
            cfg = pickle.load(f)
        theta_val = cfg.get("theta", cfg.get("power_lambda", 1))
        return [(theta_val, run_dir)], False
    return [], False


def _load_gen_gap_vs_iter_all(run_dir, theta_dirs):
    """Load gen_gap vs iteration data; prefer the top-level pickle file, otherwise merge files from theta directories."""
    iter_pkl = os.path.join(run_dir, "gen_gap_vs_iteration.pkl")
    if os.path.isfile(iter_pkl):
        with open(iter_pkl, "rb") as f:
            raw = pickle.load(f)
        # Top-level pickle format: {lam: {n: {"lam_curves": {lam: {"iters", "mean_gaps"}}}}}
        # Convert to: {n: {"theta_curves": {lam: (iters, gaps)}}}
        if not raw:
            return raw
        first_val = next(iter(raw.values()))
        sample = next(iter(first_val.values())) if isinstance(first_val, dict) and first_val else {}
        if isinstance(sample, dict) and "lam_curves" in sample:
            # Top-level format organized by lambda.
            merged = {}
            for lam, gen_full in raw.items():
                for n, ndata in gen_full.items():
                    if n not in merged:
                        merged[n] = {"n": n, "theta_curves": {}}
                    if lam in ndata.get("lam_curves", {}):
                        iters = ndata["lam_curves"][lam]["iters"]
                        gaps = ndata["lam_curves"][lam]["mean_gaps"]
                        merged[n]["theta_curves"][lam] = (iters, gaps)
            return merged
        if isinstance(first_val, dict) and "theta_curves" in (first_val if isinstance(first_val, dict) else {}):
            return raw  # Already in target format.
        return raw
    # Parallel run: merge data from each theta directory.
    gen_gap_vs_iter_all = {}
    for theta_val, theta_dir in theta_dirs:
        pkl_path = os.path.join(theta_dir, "gen_gap_vs_iteration.pkl")
        if not os.path.isfile(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        for n, (iters, gaps) in data.items():
            if n not in gen_gap_vs_iter_all:
                gen_gap_vs_iter_all[n] = {"n": n, "theta_curves": {}}
            gen_gap_vs_iter_all[n]["theta_curves"][theta_val] = (iters, gaps)
    return gen_gap_vs_iter_all


# Captions for paper figures.
CAPTION_GEN_GAP_VS_ITERATION = (
    "Generalization gap (log scale) versus iteration number for different sample sizes $n$. "
    "Each subplot corresponds to a different regularization parameter $\\lambda$."
)
CAPTION_GEN_VS_INV_SQRT_N_AND_THETA = (
    "Left: Generalization gap (log scale) versus $1/\\sqrt{n}$ for different $\\lambda$. "
    "Right: Generalization gap (log scale) versus $\\lambda$ for different sample sizes $n$."
)


def _save_caption(run_dir, filename, caption):
    """Save the caption as a text file."""
    path = os.path.join(run_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(caption)
    print(f"Saved caption: {path}")


def _plot_paper_gen_gap_vs_iteration(run_dir, curve_dirs, n_values, curve_values):
    """2x5 subplots: generalization gap vs iteration. Each subplot corresponds to one parameter value (theta or lambda), with 10 curves for sample sizes n."""
    gen_gap_vs_iter_all = _load_gen_gap_vs_iter_all(run_dir, curve_dirs)
    if not gen_gap_vs_iter_all:
        return
    n_list = sorted(gen_gap_vs_iter_all.keys())
    curve_to_plot = [t for t in curve_values if any(t in gen_gap_vs_iter_all.get(n, {}).get("theta_curves", {}) for n in n_list)]
    if not curve_to_plot or not n_list:
        return
    max_iter_global = 0
    for data in gen_gap_vs_iter_all.values():
        for iters, _ in data["theta_curves"].values():
            if len(iters) > 0:
                max_iter_global = max(max_iter_global, int(np.max(iters)))
    n_subplots = min(10, len(curve_to_plot))
    fig, axes = plt.subplots(2, 5, figsize=(25, 10))
    axes = axes.flatten()
    handles_legend, labels_legend = None, None
    use_lambda = isinstance(curve_to_plot[0], (int, np.integer)) if curve_to_plot else False
    for idx, curve_val in enumerate(curve_to_plot[:n_subplots]):
        if idx >= len(axes):
            break
        ax = axes[idx]
        for n_val in n_list:
            if curve_val not in gen_gap_vs_iter_all[n_val]["theta_curves"]:
                continue
            iters, gen_gap = gen_gap_vs_iter_all[n_val]["theta_curves"][curve_val]
            gen_gap_log = np.log10(np.maximum(np.abs(gen_gap), 1e-20))
            n_disp = _n_display(n_val)
            (h,) = ax.plot(iters, gen_gap_log, marker='o', markersize=3, label=rf'$n={n_disp}$')
            if idx == 0:
                if handles_legend is None:
                    handles_legend, labels_legend = [], []
                handles_legend.append(h)
                labels_legend.append(rf'$n={n_disp}$')
        ax.set_xlim(0, max_iter_global)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Generalization gap")
        ax.set_title(rf"$\lambda={curve_val}$" if use_lambda else rf"$\theta={curve_val}$")
    for j in range(len(curve_to_plot), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    if handles_legend is not None:
        fig.legend(handles_legend, labels_legend, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.04),
                   frameon=True, handlelength=1.8)
    fig.text(0.5, 0.01, CAPTION_GEN_GAP_VS_ITERATION, ha="center", fontsize=11,
             transform=fig.transFigure)
    fig.subplots_adjust(bottom=0.22)
    out = os.path.join(run_dir, "plot_gen_gap_vs_iteration.pdf")
    plt.savefig(out, format="pdf")
    plt.close()
    _save_caption(run_dir, "plot_gen_gap_vs_iteration_caption.txt", CAPTION_GEN_GAP_VS_ITERATION)
    print(f"Saved: {out}")


def _plot_paper_gen_vs_inv_sqrt_n_and_theta(run_dir, curve_dirs, n_values, curve_values, n_representative=10):
    """1x2 side-by-side plots: left shows generalization gap vs 1/sqrt(n), right shows generalization gap vs theta/lambda."""
    results = {}
    for _, d in curve_dirs:
        r, _ = load_saved_run(d)
        results.update(r)
    n_sorted = sorted(n_values)
    n_list = _representative_n(n_values, n_representative)
    curve_to_plot = [t for t in curve_values if (int(n_sorted[0]), float(t)) in results]
    if not curve_to_plot:
        return
    use_lambda = isinstance(curve_to_plot[0], (int, np.integer)) if curve_to_plot else False

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6))

    # Left plot: generalization gap vs 1/sqrt(n).
    x_vals = np.array([1.0 / math.sqrt(n) for n in n_sorted])
    order = np.argsort(x_vals)[::-1]
    x_plot = x_vals[order]
    for c in curve_to_plot:
        y_vals = np.array([np.abs(results[(int(n), float(c))]["gen_gap_mean"]) for n in n_sorted])
        y_vals_log = np.log10(np.maximum(y_vals, 1e-20))
        y_plot = y_vals_log[order]
        ax_left.plot(x_plot, y_plot, linestyle='-', marker='o', markersize=4,
                     label=rf'$\lambda={c}$' if use_lambda else rf'$\theta={c}$')
    ax_left.set_xlabel(r"$1/\sqrt{n}$")
    ax_left.set_ylabel("Generalization gap")
    ax_left.invert_xaxis()
    ax_left.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=True)

    # Right plot: generalization gap vs theta/lambda.
    for n in n_list:
        y_vals = np.array([np.abs(results[(int(n), float(c))]["gen_gap_mean"]) for c in curve_to_plot])
        y_vals_log = np.log10(np.maximum(y_vals, 1e-20))
        n_disp = _n_display(n)
        ax_right.plot(curve_to_plot, y_vals_log, linestyle='--', marker='o', markersize=4,
                     label=rf'$n={n_disp}$')
    ax_right.set_xlabel(r"$\lambda$" if use_lambda else r"$\theta$")
    ax_right.set_ylabel("Generalization gap")
    ax_right.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=True)

    fig.text(0.5, 0.01, CAPTION_GEN_VS_INV_SQRT_N_AND_THETA, ha="center", fontsize=11,
             transform=fig.transFigure)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out = os.path.join(run_dir, "plot_gen_vs_inv_sqrt_n_and_theta.pdf")
    plt.savefig(out, format="pdf", bbox_inches='tight')
    plt.close()
    _save_caption(run_dir, "plot_gen_vs_inv_sqrt_n_and_theta_caption.txt", CAPTION_GEN_VS_INV_SQRT_N_AND_THETA)
    print(f"Saved: {out}")


def _n_display(n):
    """Display n as a multiple of 50."""
    return int(round(n / 50) * 50)


def _representative_n(n_values, k=10):
    """Uniformly choose k representative values from n_values."""
    n_arr = np.array(n_values)
    if len(n_arr) <= k:
        return list(n_arr)
    indices = np.linspace(0, len(n_arr) - 1, k, dtype=int)
    return list(n_arr[np.unique(indices)])


def main():
    parser = argparse.ArgumentParser(description="Plot figures from saved experiment results; use absolute generalization gaps and draw all theta values.")
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="Saved result directory, for example saved_results/20260307_124115. If omitted, use the latest run under saved_results."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures; only display them.")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    saved_root = os.path.join(base, "saved_results")

    if args.run_dir:
        run_dir = os.path.abspath(args.run_dir)
        if not os.path.isdir(run_dir):
            run_dir = os.path.join(saved_root, args.run_dir)
    else:
        run_dir = get_latest_run_dir(saved_root)
        if not run_dir:
            print("No saved run found. Run Linear_regression_main.py first or specify run_dir.")
            return
        print(f"Using latest run directory: {run_dir}")

    curve_list, is_multi = get_theta_dirs(run_dir)
    if not curve_list:
        print("No valid data found; expected results.pkl or theta_*/lambda_* subdirectories.")
        return

    # Generate three figure types: gen_gap vs iteration (2x5), gen_gap vs 1/sqrt(n), and gen_gap vs curve parameter.
    if not args.no_save:
        _, first_dir = curve_list[0]
        _, config = load_saved_run(first_dir)
        n_vals = config["n_values"]
        curve_vals = config.get("lambda_values", config.get("theta_values", []))
        _plot_paper_gen_gap_vs_iteration(run_dir, curve_list, n_vals, curve_vals)
        _plot_paper_gen_vs_inv_sqrt_n_and_theta(run_dir, curve_list, n_vals, curve_vals, n_representative=10)

    print(f"Plot data source: {run_dir}")


if __name__ == "__main__":
    main()
