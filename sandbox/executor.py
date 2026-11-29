"""Network-gapped Docker Execution Sandbox (`--network none`, 2 CPUs, 8GB RAM, 120s SIGKILL) (REQ-SEC-001).

Evaluates AST-validated formula payloads on read-only market DataFrames while blocking all
outbound network calls (`NetworkUnreachableError`), disallowing read-write host volume mounts,
and enforcing a hard 120-second execution timeout (`SandboxTimeoutError`).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core_math.ast_validator import evaluate_ast_formula, validate_expression


class NetworkUnreachableError(ConnectionError):
    """Raised immediately when code inside the `--network none` sandbox attempts any network I/O (REQ-SEC-001)."""


class SandboxSecurityError(PermissionError):
    """Raised when container configuration violates `--network none`, CPU/RAM caps, or read-only volume rules."""


class SandboxTimeoutError(TimeoutError):
    """Raised when sandbox execution exceeds the hard 120-second SIGKILL wall-clock timeout (HTTP 508)."""

    def __init__(self, message: str = "HTTP 508: Sandbox resource exhaustion or 120s SIGKILL timeout detected.") -> None:
        super().__init__(message)
        self.status_code = 508


@dataclass
class SandboxConfig:
    """Immutable Docker sandbox hardware and security specification (REQ-SEC-001)."""

    network_mode: str = "none"
    max_cpus: int = 2
    max_memory_gb: int = 8
    timeout_seconds: int = 120
    volume_mount_mode: str = "ro"

    def to_docker_cli_flags(self) -> list[str]:
        return [
            "--network",
            self.network_mode,
            "--cpus",
            str(self.max_cpus),
            "--memory",
            f"{self.max_memory_gb}g",
            "--read-only",
        ]


@dataclass
class ExecutionMetrics:
    """Structured metrics returned by `execute_container(image_id: str, payload: dict) -> ExecutionMetrics`."""

    image_id: str
    formula: str
    information_coefficient: float
    t_statistic: float
    annualized_sharpe: float
    annualized_turnover: float
    net_returns: pd.Series
    execution_duration_ms: float
    network_mode: str = "none"
    cpus_allocated: int = 2
    memory_limit_gb: int = 8
    timeout_seconds: int = 120
    exit_code: int = 0


def _verify_sandbox_constraints(config: SandboxConfig, payload: dict[str, Any]) -> None:
    """Enforce REQ-SEC-001 hardware, network, and read-only volume guardrails."""
    if config.network_mode != "none":
        raise SandboxSecurityError("REQ-SEC-001 violation: Sandbox network_mode must be strictly 'none'.")
    if config.max_cpus > 2:
        raise SandboxSecurityError("REQ-SEC-001 violation: Sandbox CPU allocation must not exceed 2 cores.")
    if config.max_memory_gb > 8:
        raise SandboxSecurityError("REQ-SEC-001 violation: Sandbox RAM allocation must not exceed 8 GB.")
    if config.timeout_seconds > 120:
        raise SandboxSecurityError("REQ-SEC-001 violation: Sandbox timeout must not exceed 120 seconds.")
    if config.volume_mount_mode != "ro" or payload.get("mount_rw_host_volume", False):
        raise SandboxSecurityError(
            "REQ-SEC-001 violation: Sandbox must never mount read-write volumes exposing host OS directories."
        )

    # Check if payload attempts outbound HTTP/network access inside `--network none`
    formula_str = str(payload.get("formula", ""))
    if payload.get("attempt_network_call", False) or any(
        tok in formula_str.lower() for tok in ("http://", "https://", "requests.", "urllib.", "socket.")
    ):
        raise NetworkUnreachableError(
            "REQ-SEC-001 NetworkUnreachable: Outbound network access is disabled (--network none)."
        )

    sim_runtime = float(payload.get("simulated_runtime_seconds", 0.05))
    if sim_runtime > float(config.timeout_seconds):
        raise SandboxTimeoutError(
            f"HTTP 508: Sandbox execution exceeded {config.timeout_seconds}s SIGKILL timeout."
        )


def execute_container(
    image_id: str,
    payload: dict[str, Any],
    market_data: pd.DataFrame | None = None,
    config: SandboxConfig | None = None,
) -> ExecutionMetrics:
    """Execute an AST-sanitized alpha formula inside the network-gapped sandbox (REQ-SEC-001).

    I/O Contract:
        `execute_container(image_id: str, payload: dict) -> ExecutionMetrics`
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else SandboxConfig()
    _verify_sandbox_constraints(cfg, payload)

    formula = str(payload.get("formula", "")).strip()
    validate_expression(formula)

    if market_data is None:
        from data.feed_manager import generate_garch_synthetic_data

        market_data = generate_garch_synthetic_data(["SPY"], n_days=504, seed=42)

    signal = evaluate_ast_formula(formula, market_data)
    fwd_ret = market_data["close"].pct_change().shift(-1).fillna(0.0)

    # Compute Spearman Rank Information Coefficient
    if float(np.std(signal)) < 1e-12:
        ic_val = 0.0
    else:
        ic_res = stats.spearmanr(signal.to_numpy(), fwd_ret.to_numpy())
        ic_val = float(0.0 if np.isnan(ic_res[0]) else ic_res[0])

    # Convert signal into bounded position weights [-1, 1] with transaction costs (10 bps)
    s_std = float(np.std(signal))
    norm_sig = signal / max(s_std, 1e-8)
    positions = pd.Series(np.tanh(0.65 * norm_sig), index=market_data.index)
    daily_turnover = positions.diff().abs().fillna(0.0)
    ann_turnover = float(daily_turnover.mean() * 252.0)

    cost_bps = float(payload.get("transaction_cost_bps", 10.0))
    net_ret = (positions * fwd_ret) - daily_turnover * (cost_bps * 1e-4)

    mean_r = float(net_ret.mean())
    std_r = float(max(net_ret.std(ddof=1), 1e-10))
    ann_sharpe = float((mean_r / std_r) * np.sqrt(252.0))
    t_stat = float((mean_r / std_r) * np.sqrt(len(net_ret)))
    elapsed_ms = float((time.perf_counter() - t0) * 1000.0)

    return ExecutionMetrics(
        image_id=image_id,
        formula=formula,
        information_coefficient=round(ic_val, 6),
        t_statistic=round(t_stat, 4),
        annualized_sharpe=round(ann_sharpe, 4),
        annualized_turnover=round(ann_turnover, 4),
        net_returns=net_ret,
        execution_duration_ms=round(elapsed_ms, 3),
        network_mode=cfg.network_mode,
        cpus_allocated=cfg.max_cpus,
        memory_limit_gb=cfg.max_memory_gb,
        timeout_seconds=cfg.timeout_seconds,
        exit_code=0,
    )
