"""
Linear regression SGLD experiment: Y = sign(Y_tilde) |Y_tilde|^lambda, theta = 1/lambda, eta_t = 1/t^theta.
lambda in [1, 2, ..., 10]; parallel execution over lambda is supported.
Run: python Linear_regression_main.py
"""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

LAMBDA_VALUES = list(range(1, 11))  # [1, 2, ..., 10]


# =========================================================
# 1. Data generation: Y = sign(Y_tilde)|Y_tilde|^lambda
# =========================================================
def monotone_power_transform(z, lam):
    """Y = sign(Y_tilde) |Y_tilde|^lambda."""
    return np.sign(z) * (np.abs(z) ** lam)


def generate_dataset(n, lam, beta0, rng):
    """X_i ~ Unif([0,1]^2), Y_tilde_i|X_i ~ N(X_i' beta_0, 1), Y_i = sign(Y_tilde_i)|Y_tilde_i|^lambda."""
    d = len(beta0)
    X = rng.uniform(0.0, 1.0, size=(n, d))
    eps = rng.normal(loc=0.0, scale=1.0, size=n)
    y_latent = X @ beta0 + eps
    y_obs = monotone_power_transform(y_latent, lam)
    return X, y_obs, y_latent


# =========================================================
# 2. Loss / gradient
# =========================================================
def mse_risk(beta, X, y):
    """R_hat(beta) = (1/n) sum_i (y_i - x_i' beta)^2."""
    return np.mean((y - X @ beta) ** 2)


def mse_gradient(beta, X_batch, y_batch):
    """g(w,B) = |B|^{-1} sum_{k in B} 2(X_k' w - Y_k) X_k."""
    residual = X_batch @ beta - y_batch
    return 2.0 * (X_batch.T @ residual) / X_batch.shape[0]


# =========================================================
# 3. SGLD: eta_t = 1/t^theta, theta = 1/lambda
# =========================================================
def sgld_linear_regression(X, y, lam, K=100, batch_size=1, beta_init=None, rng=None):
    """
    W_{t+1} = W_t - eta_t g(W_t, B_t) + epsilon_t, epsilon_t ~ N(0, I_d).
    eta_t = 1/t^theta, theta=1/lambda. |B_t|=1, T=100n.
    """
    if rng is None:
        rng = np.random.default_rng(12345)
    theta = 1.0 / lam  # step-size decay exponent
    n, d = X.shape
    T = n * K
    beta = np.zeros(d, dtype=float) if beta_init is None else beta_init.astype(float).copy()
    path = np.zeros((T + 1, d), dtype=float)
    path[0] = beta.copy()
    for t in range(1, T + 1):
        eta_t = 1.0 / (t ** theta)
        b = min(batch_size, n)
        idx = rng.choice(n, size=b, replace=False)
        grad_t = mse_gradient(beta, X[idx], y[idx])
        noise_t = rng.normal(loc=0.0, scale=1.0, size=d)
        beta = beta - eta_t * grad_t + noise_t
        path[t] = beta.copy()
    return beta, path


# =========================================================
# 4. One run & gen-gap path
# =========================================================
def one_run(n, lam, beta0, K, batch_size, n_test, rng):
    """One repetition: generate train/test, SGLD, return |test_risk - train_risk| and stats."""
    X_train, y_train, _ = generate_dataset(n, lam, beta0, rng)
    beta_hat, _ = sgld_linear_regression(X_train, y_train, lam=lam, K=K, batch_size=batch_size, rng=rng)
    X_test, y_test, _ = generate_dataset(n_test, lam, beta0, rng)
    train_risk = mse_risk(beta_hat, X_train, y_train)
    test_risk = mse_risk(beta_hat, X_test, y_test)
    gen_gap = np.abs(test_risk - train_risk)
    param_error = np.sum((beta_hat - beta0) ** 2)
    return {
        "beta_hat": beta_hat,
        "train_risk": train_risk,
        "test_risk": test_risk,
        "gen_gap": gen_gap,
        "param_error": param_error,
    }


def one_run_gen_gap_path(n, lam, beta0, K, batch_size, n_test, rng, n_checkpoints=100):
    """One run, record |test_risk - train_risk| along SGLD path at n_checkpoints."""
    X_train, y_train, _ = generate_dataset(n, lam, beta0, rng)
    X_test, y_test, _ = generate_dataset(n_test, lam, beta0, rng)
    _, path = sgld_linear_regression(X_train, y_train, lam=lam, K=K, batch_size=batch_size, rng=rng)
    T = path.shape[0] - 1
    indices = np.unique(np.linspace(0, T, min(n_checkpoints, T + 1), dtype=int))
    gen_gaps = []
    for i in indices:
        tr = mse_risk(path[i], X_train, y_train)
        te = mse_risk(path[i], X_test, y_test)
        gen_gaps.append(np.abs(te - tr))
    return indices, np.array(gen_gaps)


def collect_gen_gap_vs_iteration(n, lam_values, beta0, K, batch_size, n_test, n_repeats, seed, n_checkpoints=100):
    """For fixed n, collect the gen_gap path over n_repeats for each lambda and return detailed iteration results."""
    rng = np.random.default_rng(seed)
    lam_curves = {}
    for lam in lam_values:
        all_iters, all_gaps_list = None, []
        for _ in range(n_repeats):
            iters, gaps = one_run_gen_gap_path(n, lam, beta0, K, batch_size, n_test, rng, n_checkpoints)
            if all_iters is None:
                all_iters = iters
            all_gaps_list.append(gaps)
        mean_gaps = np.mean(np.array(all_gaps_list), axis=0)
        lam_curves[lam] = {
            "iters": all_iters,
            "mean_gaps": mean_gaps,
            "all_repeats": all_gaps_list,  # full path for each repeated run
        }
    return {"n": n, "lam_curves": lam_curves}


# =========================================================
# 5. Repeated experiment
# =========================================================
def _run_one_cell(args):
    """One (n, lambda) cell: n_repeats of one_run, return (n, lam, cell_dict)."""
    (n, lam, seed, n_repeats, beta0, K, batch_size, n_test) = args
    rng = np.random.default_rng(int((seed + n * 10007 + lam * 100003) % (2**31)))
    gen_gaps, train_risks, test_risks, param_errors = [], [], [], []
    for _ in range(n_repeats):
        out = one_run(n, lam, beta0, K, batch_size, n_test, rng)
        gen_gaps.append(out["gen_gap"])
        train_risks.append(out["train_risk"])
        test_risks.append(out["test_risk"])
        param_errors.append(out["param_error"])
    gen_gaps = np.array(gen_gaps)
    train_risks = np.array(train_risks)
    test_risks = np.array(test_risks)
    param_errors = np.array(param_errors)
    return (n, lam, {
        "gen_gap_mean": float(np.mean(gen_gaps)),
        "gen_gap_std": float(np.std(gen_gaps, ddof=1)) if len(gen_gaps) > 1 else 0.0,
        "train_risk_mean": float(np.mean(train_risks)),
        "test_risk_mean": float(np.mean(test_risks)),
        "param_error_mean": float(np.mean(param_errors)),
        "all_gen_gaps": gen_gaps.copy(),
        "all_train_risks": train_risks.copy(),
        "all_test_risks": test_risks.copy(),
    })


def run_experiment_one_lambda(lam, n_values, beta0, K, batch_size, n_test, n_repeats, seed, n_jobs):
    """Run the full experiment for one lambda and return results plus gen_gap_vs_iter."""
    lam_values = [lam]
    grid = [(n, lam) for n in n_values]
    args_list = [(n, lam, seed, n_repeats, beta0, K, batch_size, n_test) for n in n_values]

    if n_jobs <= 1:
        rng = np.random.default_rng(seed)
        results = {}
        for n in n_values:
            gen_gaps, train_risks, test_risks, param_errors = [], [], [], []
            for _ in range(n_repeats):
                out = one_run(n, lam, beta0, K, batch_size, n_test, rng)
                gen_gaps.append(out["gen_gap"])
                train_risks.append(out["train_risk"])
                test_risks.append(out["test_risk"])
                param_errors.append(out["param_error"])
            gen_gaps = np.array(gen_gaps)
            train_risks = np.array(train_risks)
            test_risks = np.array(test_risks)
            param_errors = np.array(param_errors)
            results[(n, lam)] = {
                "gen_gap_mean": float(np.mean(gen_gaps)),
                "gen_gap_std": float(np.std(gen_gaps, ddof=1)) if len(gen_gaps) > 1 else 0.0,
                "train_risk_mean": float(np.mean(train_risks)),
                "test_risk_mean": float(np.mean(test_risks)),
                "param_error_mean": float(np.mean(param_errors)),
                "all_gen_gaps": gen_gaps.copy(),
                "all_train_risks": train_risks.copy(),
                "all_test_risks": test_risks.copy(),
            }
            print(f"  [lambda={lam}] n={n:4d}, mean gen gap={np.mean(gen_gaps):.6f}")
    else:
        results = {}
        n_workers = min(n_jobs, len(grid))
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_run_one_cell, a): a for a in args_list}
            done = 0
            for future in as_completed(futures):
                n, l, cell_dict = future.result()
                results[(n, l)] = cell_dict
                done += 1
                print(f"  [lambda={lam}] [{done}/{len(grid)}] n={n:4d}, mean gen gap={cell_dict['gen_gap_mean']:.6f}")

    n_arr = np.array(n_values)
    n_rep_indices = np.linspace(0, len(n_arr) - 1, 10, dtype=int)
    n_list = list(n_arr[np.unique(n_rep_indices)])

    gen_gap_vs_iter = {}
    for n in n_list:
        gen_gap_vs_iter[n] = collect_gen_gap_vs_iteration(
            n, lam_values, beta0, K, batch_size, n_test, n_repeats, seed, n_checkpoints=100
        )

    return results, gen_gap_vs_iter


def _run_one_lambda(args):
    """Parallel task: run the full experiment for one lambda."""
    (lam, n_values, beta0, K, batch_size, n_test, n_repeats, seed, n_jobs) = args
    results, gen_gap_vs_iter = run_experiment_one_lambda(
        lam, n_values, beta0, K, batch_size, n_test, n_repeats, seed, n_jobs
    )
    return lam, results, gen_gap_vs_iter


# =========================================================
# 6. Main
# =========================================================
if __name__ == "__main__":
    beta0 = np.array([1.0, -1.0], dtype=float)
    n_values = np.unique(np.linspace(50, 3000, 40, dtype=int)).tolist()
    lambda_values = LAMBDA_VALUES  # [1, 2, ..., 10]

    K, batch_size = 100, 1
    n_test, n_repeats, seed = 10000, 30, 2026
    n_jobs = 4
    parallel_over_lambda = True  # whether to parallelize over different lambda values

    save_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "saved_results",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(save_dir, exist_ok=True)

    config = {
        "n_values": n_values,
        "lambda_values": lambda_values,
        "beta0": beta0.tolist(),
        "K": K, "batch_size": batch_size,
        "n_test": n_test, "n_repeats": n_repeats, "seed": seed,
    }
    with open(os.path.join(save_dir, "config.pkl"), "wb") as f:
        pickle.dump(config, f)

    if parallel_over_lambda:
        print("Parallel over lambda...")
        args_list = [
            (lam, n_values, beta0, K, batch_size, n_test, n_repeats, seed, n_jobs)
            for lam in lambda_values
        ]
        n_lam_workers = min(10, len(lambda_values))
        with ProcessPoolExecutor(max_workers=n_lam_workers) as executor:
            futures = {executor.submit(_run_one_lambda, a): a for a in args_list}
            for future in as_completed(futures):
                lam, results, gen_gap_vs_iter = future.result()
                lam_dir = os.path.join(save_dir, f"lambda_{lam}")
                os.makedirs(lam_dir, exist_ok=True)
                results_lam = {(n, lam): results[(n, lam)] for n in n_values}
                with open(os.path.join(lam_dir, "results.pkl"), "wb") as f:
                    pickle.dump(results_lam, f)
                cfg = {**config, "lambda": lam}
                with open(os.path.join(lam_dir, "config.pkl"), "wb") as f:
                    pickle.dump(cfg, f)
                with open(os.path.join(lam_dir, "summary.txt"), "w", encoding="utf-8") as f:
                    f.write(f"lambda={lam}\n")
                    for (n, l), v in sorted(results_lam.items()):
                        f.write(
                            f"  n={n}, lambda={l}: gen_gap_mean={v['gen_gap_mean']:.6f}, gen_gap_std={v['gen_gap_std']:.6f}, "
                            f"train_risk_mean={v['train_risk_mean']:.6f}, test_risk_mean={v['test_risk_mean']:.6f}, "
                            f"param_error_mean={v['param_error_mean']:.6f}\n"
                        )
                gen_iter_simple = {
                    n: (gen_gap_vs_iter[n]["lam_curves"][lam]["iters"], gen_gap_vs_iter[n]["lam_curves"][lam]["mean_gaps"])
                    for n in gen_gap_vs_iter if lam in gen_gap_vs_iter[n]["lam_curves"]
                }
                with open(os.path.join(lam_dir, "gen_gap_vs_iteration.pkl"), "wb") as f:
                    pickle.dump(gen_iter_simple, f)
                with open(os.path.join(lam_dir, "gen_gap_vs_iteration_detailed.pkl"), "wb") as f:
                    pickle.dump(gen_gap_vs_iter, f)
                print(f"Saved {lam_dir}")
    else:
        all_results = {}
        gen_gap_vs_iter_all = {}
        for lam in lambda_values:
            print(f"Running lambda={lam}...")
            results, gen_gap_vs_iter = run_experiment_one_lambda(
                lam, n_values, beta0, K, batch_size, n_test, n_repeats, seed, n_jobs
            )
            all_results.update(results)
            gen_gap_vs_iter_all[lam] = gen_gap_vs_iter

        with open(os.path.join(save_dir, "gen_gap_vs_iteration.pkl"), "wb") as f:
            pickle.dump(gen_gap_vs_iter_all, f)

        for lam in lambda_values:
            lam_dir = os.path.join(save_dir, f"lambda_{lam}")
            os.makedirs(lam_dir, exist_ok=True)
            results_lam = {(n, lam): all_results[(n, lam)] for n in n_values}
            with open(os.path.join(lam_dir, "results.pkl"), "wb") as f:
                pickle.dump(results_lam, f)
            cfg = {**config, "lambda": lam}
            with open(os.path.join(lam_dir, "config.pkl"), "wb") as f:
                pickle.dump(cfg, f)
            with open(os.path.join(lam_dir, "summary.txt"), "w", encoding="utf-8") as f:
                f.write(f"lambda={lam}\n")
                for (n, l), v in sorted(results_lam.items()):
                    f.write(
                        f"  n={n}, lambda={l}: gen_gap_mean={v['gen_gap_mean']:.6f}, gen_gap_std={v['gen_gap_std']:.6f}, "
                        f"train_risk_mean={v['train_risk_mean']:.6f}, test_risk_mean={v['test_risk_mean']:.6f}, "
                        f"param_error_mean={v['param_error_mean']:.6f}\n"
                    )
            gen_full = gen_gap_vs_iter_all[lam]
            gen_iter_simple = {
                n: (gen_full[n]["lam_curves"][lam]["iters"], gen_full[n]["lam_curves"][lam]["mean_gaps"])
                for n in gen_full if lam in gen_full[n]["lam_curves"]
            }
            with open(os.path.join(lam_dir, "gen_gap_vs_iteration.pkl"), "wb") as f:
                pickle.dump(gen_iter_simple, f)
            with open(os.path.join(lam_dir, "gen_gap_vs_iteration_detailed.pkl"), "wb") as f:
                pickle.dump(gen_full, f)
            print(f"Saved {lam_dir}")

    print(f"Done. Results in {save_dir}")
