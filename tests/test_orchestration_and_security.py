"""Unit and BDD tests for REQ-ORCH-001, REQ-ORCH-002, REQ-SEC-001, and REQ-SEC-002."""

from __future__ import annotations

from uuid import UUID
import pandas as pd
import pytest

from api.routes.gate import (
    GateAuthorizationError,
    HumanReviewGateController,
    review_gate_endpoint,
)
from core_math.ast_validator import (
    ASTValidationError,
    evaluate_ast_formula,
    validate_expression,
)
from ledger.db_manager import (
    LedgerMonotonicityError,
    PreRegistrationLedger,
    register_hypothesis,
)
from sandbox.executor import (
    NetworkUnreachableError,
    SandboxConfig,
    SandboxSecurityError,
    SandboxTimeoutError,
    execute_container,
)


def test_req_orch_001_atomic_ledger_insert_and_monotonic_trial_count(
    memory_ledger: PreRegistrationLedger,
) -> None:
    """REQ-ORCH-001: Atomic INSERT increments global trial count by 1 and rejects any decrement or reset."""
    assert memory_ledger.get_trial_count() == 0

    uid1 = register_hypothesis(
        {"name": "vol_adjusted_momentum", "formula": "(close - sma_20) / std_20"},
        ledger=memory_ledger,
    )
    assert isinstance(uid1, UUID)
    assert memory_ledger.get_trial_count() == 1

    uid2 = register_hypothesis(
        {"name": "short_horizon_reversal", "formula": "tanh(zscore_20)"},
        ledger=memory_ledger,
    )
    assert isinstance(uid2, UUID)
    assert uid1 != uid2
    assert memory_ledger.get_trial_count() == 2

    # Guardrail: Reject any attempt to decrement or reset N
    with pytest.raises(LedgerMonotonicityError):
        memory_ledger.set_trial_count(1)

    with pytest.raises(LedgerMonotonicityError):
        memory_ledger.set_trial_count(2)

    with pytest.raises(LedgerMonotonicityError):
        memory_ledger.reset_trials()


def test_req_orch_002_human_review_gate_suspends_and_requires_authenticated_approval(
    gate_controller: HumanReviewGateController,
) -> None:
    """REQ-ORCH-002: Suspend at Phase 1 Vectorized Screening Passed until POST /review receives valid approval."""
    run_id = "run-001-hil-gate"
    gate_controller.register_run_at_gate(run_id)

    # Guardrail: Attempting to proceed to Event Driven Backtest before approval raises GateAuthorizationError
    with pytest.raises(GateAuthorizationError):
        gate_controller.assert_can_transition_to_event_driven(run_id)

    # Invalid/missing token returns HTTP 403 Forbidden
    unauth = review_gate_endpoint(
        run_id=run_id,
        payload={"decision": "approve", "reviewer_notes": "Looks good"},
        auth_token="invalid-token",
        controller=gate_controller,
    )
    assert unauth.status_code == 403
    with pytest.raises(GateAuthorizationError):
        gate_controller.assert_can_transition_to_event_driven(run_id)

    # Explicit rejection returns HTTP 200 and routes back to Hypothesis Generation
    rejected = review_gate_endpoint(
        run_id=run_id,
        payload={"decision": "reject", "reviewer_notes": "Spurious correlation"},
        auth_token="Bearer institutional-quant-reviewer-token",
        controller=gate_controller,
    )
    assert rejected.status_code == 200
    assert rejected.next_state == "Hypothesis Generation"
    with pytest.raises(GateAuthorizationError):
        gate_controller.assert_can_transition_to_event_driven(run_id)

    # Explicit authenticated approval transitions to Event Driven Backtest
    approved = review_gate_endpoint(
        run_id=run_id,
        payload={"decision": "approve", "reviewer_notes": "Sound economic mechanism"},
        auth_token="Bearer institutional-quant-reviewer-token",
        controller=gate_controller,
    )
    assert approved.status_code == 200
    assert approved.next_state == "Event Driven Backtest"
    gate_controller.assert_can_transition_to_event_driven(run_id)


def test_req_sec_001_network_gapped_docker_sandbox_and_resource_guardrails(
    sample_market_df: pd.DataFrame,
) -> None:
    """REQ-SEC-001: Execute with '--network none', 2 CPUs, 8GB RAM, and 120s timeout; block HTTP calls and RW mounts."""
    cfg = SandboxConfig()
    assert cfg.to_docker_cli_flags() == [
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "8g",
        "--read-only",
    ]

    metrics = execute_container(
        image_id="quantagents-sandbox:1.0",
        payload={"formula": "tanh((close - sma_20) / std_20)"},
        market_data=sample_market_df,
        config=cfg,
    )
    assert metrics.exit_code == 0
    assert metrics.network_mode == "none"
    assert metrics.cpus_allocated == 2
    assert metrics.memory_limit_gb == 8
    assert metrics.timeout_seconds == 120

    # Outbound HTTP GET attempt inside sandbox raises NetworkUnreachableError immediately
    with pytest.raises(NetworkUnreachableError):
        execute_container(
            image_id="quantagents-sandbox:1.0",
            payload={"formula": "tanh((close - sma_20) / std_20)", "attempt_network_call": True},
            market_data=sample_market_df,
            config=cfg,
        )

    # Read-write host volume mount raises SandboxSecurityError
    with pytest.raises(SandboxSecurityError):
        execute_container(
            image_id="quantagents-sandbox:1.0",
            payload={"formula": "tanh((close - sma_20) / std_20)", "mount_rw_host_volume": True},
            market_data=sample_market_df,
            config=cfg,
        )

    # Runtime exceeding 120s raises SandboxTimeoutError (HTTP 508)
    with pytest.raises(SandboxTimeoutError) as exc_info:
        execute_container(
            image_id="quantagents-sandbox:1.0",
            payload={"formula": "tanh((close - sma_20) / std_20)", "simulated_runtime_seconds": 125.0},
            market_data=sample_market_df,
            config=cfg,
        )
    assert exc_info.value.status_code == 508


def test_req_sec_002_ast_parser_whitelist_and_injection_rejection(
    sample_market_df: pd.DataFrame,
) -> None:
    """REQ-SEC-002: Accept whitelisted mathematical formulas and reject 'import os' or 'os.system()' with HTTP 422."""
    valid_formula = "tanh((mom_60 - mom_20) / vol_20) - 0.35 * tanh((close - sma_20) / std_20)"
    assert validate_expression(valid_formula) is True
    series = evaluate_ast_formula(valid_formula, sample_market_df)
    assert len(series) == len(sample_market_df)

    malicious_payloads = [
        "import os",
        "os.system('rm -rf /')",
        "__import__('os').system('ls')",
        "eval('close + 1')",
        "open('/etc/passwd')",
        "close.__class__.__mro__",
    ]
    for bad in malicious_payloads:
        with pytest.raises(ASTValidationError) as exc_info:
            validate_expression(bad)
        assert exc_info.value.status_code == 422
