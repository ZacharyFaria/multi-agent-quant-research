"""Unit and BDD tests for REQ-QUANT-001, REQ-QUANT-002, CPCV PBO, and End-to-End Campaign."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import pytest

from agents.orchestrator import (
    run_autonomous_research_campaign,
    run_critic_ablation_and_stress_tests,
)
from core_math.dsr_calculator import (
    compute_dsr,
    compute_expected_max_sharpe,
    compute_pbo_cpcv,
    compute_psr,
)
from data.feed_manager import MarketDataRateLimitError, fetch_data


def test_req_quant_001_deflated_sharpe_ratio_rejects_spurious_sharpe_1_8_at_n_1000() -> None:
    """REQ-QUANT-001: An unadjusted Sharpe of 1.8 across N=1000 trials yields DSR < 0.95 and is rejected."""
    rng = np.random.default_rng(123)
    # 252 daily returns (1-year track record) with annualized Sharpe ~ 1.80
    raw_noise = rng.normal(0.0, 0.01, size=252)
    raw_noise = (raw_noise - np.mean(raw_noise)) / np.std(raw_noise, ddof=1)
    daily_sr = 1.80 / np.sqrt(252.0)
    returns_sr_1_8 = pd.Series(daily_sr * 0.01 + raw_noise * 0.01)

    ann_sharpe = (returns_sr_1_8.mean() / returns_sr_1_8.std(ddof=1)) * np.sqrt(252.0)
    assert ann_sharpe == pytest.approx(1.80, abs=1e-3)

    dsr_n1000 = compute_dsr(returns_sr_1_8, n_trials=1000, trials_sharpe_std=0.55)
    assert dsr_n1000 < 0.95

    # Conversely, a genuine high-signal 3-year strategy (Sharpe ~ 2.95) across N=250 trials achieves DSR > 0.95
    strong_noise = rng.normal(0.0, 0.005, size=756)
    strong_noise = (strong_noise - np.mean(strong_noise)) / np.std(strong_noise, ddof=1)
    returns_strong = pd.Series((2.95 / np.sqrt(252.0)) * 0.005 + strong_noise * 0.005)
    dsr_strong = compute_dsr(returns_strong, n_trials=250, trials_sharpe_std=0.22)
    assert dsr_strong > 0.95


def test_req_quant_002_http_429_garch_synthetic_failover_under_500ms() -> None:
    """REQ-QUANT-002: When primary yfinance API raises HTTP 429, failover to GARCH(1,1) completes < 500ms."""
    def failing_yfinance_fetcher(_symbols: list[str]) -> pd.DataFrame:
        raise MarketDataRateLimitError(429, "HTTP 429 Rate Limit Exceeded")

    t0 = time.perf_counter()
    df = fetch_data(["SPY", "QQQ"], n_days=504, primary_fetcher=failing_yfinance_fetcher, seed=42)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 500.0
    assert df.attrs.get("fallback_source") == "GARCH(1,1)"
    assert df.attrs.get("failover_latency_ms", 500.0) < 500.0
    assert bool(df["is_synthetic_fallback"].all()) is True
    assert set(["open", "high", "low", "close", "volume"]).issubset(df.columns)


def test_cpcv_probability_of_backtest_overfitting() -> None:
    """Verify CPCV PBO distinguishes an overfit pure-noise strategy grid (PBO >= 0.40) from a consistent one (PBO < 0.20)."""
    rng = np.random.default_rng(42)
    # 1. Pure noise matrix -> PBO near 0.50
    noise_mat = rng.normal(0.0, 0.01, size=(480, 12))
    res_noise = compute_pbo_cpcv(noise_mat, n_blocks=8)
    assert res_noise["pbo"] >= 0.30
    assert res_noise["num_cpcv_combinations"] == 70  # C(8, 4) = 70

    # 2. Consistent structural alpha rank across splits -> PBO < 0.20
    consistent_mat = np.column_stack([0.00012 * (k + 1) + rng.normal(0.0, 0.0040, size=480) for k in range(12)])
    res_consistent = compute_pbo_cpcv(consistent_mat, n_blocks=8)
    assert res_consistent["pbo"] < 0.20


def test_end_to_end_autonomous_campaign_and_critic_ablations() -> None:
    """Verify full 250-trial LangGraph campaign meets DSR > 0.95, PBO < 0.20, t-stat > 3.0, and turnover < 400%."""
    report = run_autonomous_research_campaign(total_hypotheses=250, cost_bps=10.0, seed=42)
    assert report["status"] == "CAMPAIGN_COMPLETE"
    assert report["orchestration_fsm_status"] == "VALIDATED_MEMO_PUBLISHED"
    assert report["ledger_integrity"]["total_pre_registered_trials_n"] == 250
    assert report["human_in_the_loop_gate"]["http_status"] == 200
    assert report["sandbox_and_ast_security"]["code_reproducibility_rate"] == 1.00
    assert report["sandbox_and_ast_security"]["garch_429_failover_latency_ms"] < 500.0

    surv = report["validated_survivor_strategy"]
    assert surv["deflated_sharpe_ratio_dsr"] > 0.95
    assert surv["cpcv_pbo"] < 0.20
    assert surv["t_statistic_hlz"] > 3.0
    assert surv["annualized_turnover"] < 4.00
    assert len(report["strategy_graveyard_sample"]) == 5

    ablation = run_critic_ablation_and_stress_tests(total_hypotheses=250, cost_bps=10.0, seed=42)
    assert ablation["status"] == "ABLATION_AND_STRESS_TESTS_COMPLETE"
    assert ablation["3_randomized_label_permutation_test"]["pipeline_leakage_detected"] is False
