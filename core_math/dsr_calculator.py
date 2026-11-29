"""Deflated Sharpe Ratio (DSR), Probabilistic Sharpe Ratio (PSR), and Combinatorial Purged
Cross-Validation (CPCV) Probability of Backtest Overfitting (PBO) calculators (REQ-QUANT-001).

Implements Bailey & Lopez de Prado (2014) Extreme Value Theory (EVT) multiplicity correction
incorporating sample skewness, kurtosis, track record length T, and the global SQLite ledger
trial count N.
"""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats


EULER_MASCHERONI = 0.5772156649015329


def compute_expected_max_sharpe(
    n_trials: int,
    trials_sharpe_std: float = 0.55,
) -> float:
    """Compute the expected maximum annualized Sharpe ratio `SR*_0` under the null hypothesis
    across `n_trials` independent trials via Extreme Value Theory (Bailey & Lopez de Prado, 2014):

        SR*_0 = sqrt(V[{SR_n}]) * ((1 - gamma) * Z^{-1}(1 - 1/N) + gamma * Z^{-1}(1 - 1/(N * e)))
    """
    n = max(int(n_trials), 1)
    if n == 1:
        return 0.0
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n * np.e)))
    return float(trials_sharpe_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def compute_psr(
    returns_series: pd.Series | np.ndarray,
    benchmark_sharpe_annual: float = 0.0,
    periods_per_year: float = 252.0,
) -> float:
    """Compute the Probabilistic Sharpe Ratio `PSR(SR*)` incorporating sample skewness (gamma_3)
    and kurtosis (gamma_4) (REQ-QUANT-001):

        PSR(SR*) = Phi( ((SR_hat - SR*) * sqrt(T - 1)) / sqrt(1 - gamma_3 * SR_hat + ((gamma_4 - 1)/4) * SR_hat^2) )
    """
    r = np.asarray(returns_series, dtype=np.float64).reshape(-1)
    t_len = len(r)
    if t_len < 3:
        return 0.0

    mean_r = float(np.mean(r))
    std_r = float(max(np.std(r, ddof=1), 1e-10))
    sr_non_ann = mean_r / std_r
    sr_star_non_ann = float(benchmark_sharpe_annual) / np.sqrt(periods_per_year)

    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    var_term = 1.0 - skew * sr_non_ann + ((kurt - 1.0) / 4.0) * (sr_non_ann ** 2)
    denom = float(np.sqrt(max(var_term, 1e-12)))
    z_score = float(((sr_non_ann - sr_star_non_ann) * np.sqrt(t_len - 1.0)) / denom)
    return float(stats.norm.cdf(z_score))


def compute_dsr(
    returns_series: pd.Series | np.ndarray,
    n_trials: int,
    trials_sharpe_std: float = 0.55,
    periods_per_year: float = 252.0,
) -> float:
    """Calculate the Deflated Sharpe Ratio (DSR) utilizing the global ledger trial count `n_trials` (REQ-QUANT-001).

    I/O Contract:
        `compute_dsr(returns_series: pd.Series, n_trials: int) -> float`

    Guardrail:
        Computes the Extreme Value Theory deflated hurdle `SR*_0` across `n_trials` and evaluates
        the Probabilistic Sharpe Ratio incorporating sample skewness and kurtosis.
    """
    sr_star_annual = compute_expected_max_sharpe(
        n_trials=max(int(n_trials), 1),
        trials_sharpe_std=trials_sharpe_std,
    )
    dsr_val = compute_psr(
        returns_series=returns_series,
        benchmark_sharpe_annual=sr_star_annual,
        periods_per_year=periods_per_year,
    )
    return round(float(dsr_val), 6)


def compute_pbo_cpcv(
    strategy_returns_matrix: np.ndarray,
    n_blocks: int = 8,
    purge_window: int = 5,
    embargo_window: int = 5,
) -> dict[str, float]:
    """Compute the Probability of Backtest Overfitting (PBO) via Combinatorial Purged Cross-Validation (CPCV).

    Parameters
    ----------
    strategy_returns_matrix : np.ndarray of shape (T, M)
        Return matrix across T time steps and M candidate strategy configurations.
    n_blocks : int, default=8
        Even number of chronological blocks S (generating C(S, S/2) combinatorial train/test splits).
    """
    mat = np.asarray(strategy_returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("strategy_returns_matrix must have shape (T, M) with M >= 2 strategies.")

    t_obs, n_strats = mat.shape
    s_blocks = max(int(n_blocks) - (int(n_blocks) % 2), 4)
    block_indices = np.array_split(np.arange(t_obs), s_blocks)
    half = s_blocks // 2

    logits: list[float] = []
    for train_combo in combinations(range(s_blocks), half):
        test_combo = tuple(b for b in range(s_blocks) if b not in train_combo)
        raw_train = np.concatenate([block_indices[b] for b in train_combo])
        test_idx = np.concatenate([block_indices[b] for b in test_combo])

        # Apply purging and embargoing around each test block boundary
        forbidden = np.zeros(t_obs, dtype=bool)
        forbidden[test_idx] = True
        for b in test_combo:
            b_arr = block_indices[b]
            p_start = max(0, int(b_arr[0]) - purge_window)
            e_end = min(t_obs - 1, int(b_arr[-1]) + embargo_window)
            forbidden[p_start : e_end + 1] = True

        train_idx = raw_train[~forbidden[raw_train]]
        if len(train_idx) < 10 or len(test_idx) < 10:
            continue

        train_slice = mat[train_idx]
        test_slice = mat[test_idx]

        is_sharpes = np.mean(train_slice, axis=0) / np.maximum(np.std(train_slice, axis=0, ddof=1), 1e-10)
        oos_sharpes = np.mean(test_slice, axis=0) / np.maximum(np.std(test_slice, axis=0, ddof=1), 1e-10)

        best_is = int(np.argmax(is_sharpes))
        ranks = stats.rankdata(oos_sharpes, method="average")
        omega = float(np.clip(ranks[best_is] / (n_strats + 1.0), 1e-4, 1.0 - 1e-4))
        logit = float(np.log(omega / (1.0 - omega)))
        logits.append(logit)

    logits_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logits_arr <= 0.0)) if len(logits_arr) > 0 else 0.5
    return {
        "pbo": round(pbo, 4),
        "median_logit": round(float(np.median(logits_arr)) if len(logits_arr) > 0 else 0.0, 4),
        "num_cpcv_combinations": len(logits_arr),
    }
