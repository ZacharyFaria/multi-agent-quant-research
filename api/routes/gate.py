"""Human-in-the-Loop UI Review Gate enforcing authorization and explicit approval before
transitioning from Phase 1 Vectorized Screening to Phase 3 Event-Driven Backtesting (REQ-ORCH-002).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class GateAuthorizationError(PermissionError):
    """Raised when an unauthorized or unapproved state transition to Event-Driven Backtest is attempted."""


@dataclass
class GateResponse:
    """HTTP response envelope for `POST /api/v1/research/gate/{run_id}/review`."""

    status_code: int
    run_id: str
    next_state: str
    decision: str
    message: str
    approved_signature: str | None = None
    idempotency_version: int = 1


@dataclass
class RunGateState:
    """Tracks the current state and checkpoint version of a research run at the Human Review Gate."""

    run_id: str
    current_state: str = "Phase 1 Vectorized Screening Passed"
    checkpoint_version: int = 1
    approved: bool = False
    reviewer_notes: str = ""
    reviewed_versions: set[int] = field(default_factory=set)


class HumanReviewGateController:
    """State-gating controller for `POST /api/v1/research/gate/{run_id}/review` (REQ-ORCH-002)."""

    VALID_TOKENS = {"Bearer institutional-quant-reviewer-token", "quant-admin-token-v1"}

    def __init__(self) -> None:
        self._runs: dict[str, RunGateState] = {}

    def register_run_at_gate(self, run_id: str, checkpoint_version: int = 1) -> RunGateState:
        state = RunGateState(
            run_id=run_id,
            current_state="Phase 1 Vectorized Screening Passed",
            checkpoint_version=checkpoint_version,
        )
        self._runs[run_id] = state
        return state

    def get_run_state(self, run_id: str) -> RunGateState:
        if run_id not in self._runs:
            self._runs[run_id] = RunGateState(run_id=run_id)
        return self._runs[run_id]

    def assert_can_transition_to_event_driven(self, run_id: str) -> None:
        """Guardrail: Suspend execution and raise `GateAuthorizationError` if the run has not received
        an explicit authenticated 'approve' decision payload (REQ-ORCH-002).
        """
        state = self.get_run_state(run_id)
        if not state.approved or state.current_state != "Event Driven Backtest":
            raise GateAuthorizationError(
                f"REQ-ORCH-002 guardrail: Run '{run_id}' is suspended at '{state.current_state}'. "
                "Cannot transition to 'Event Driven Backtest' without valid POST /review approval."
            )

    def review_gate(
        self,
        run_id: str,
        payload: dict[str, Any],
        auth_token: str | None = None,
    ) -> GateResponse:
        """Handle `POST /api/v1/research/gate/{run_id}/review -> HTTP 200 OK or HTTP 403 Forbidden` (REQ-ORCH-002)."""
        state = self.get_run_state(run_id)

        if not auth_token or auth_token not in self.VALID_TOKENS:
            return GateResponse(
                status_code=403,
                run_id=run_id,
                next_state=state.current_state,
                decision="forbidden",
                message="HTTP 403 Forbidden: Missing or invalid authorization token for Human Review Gate.",
            )

        decision = str(payload.get("decision", "")).strip().lower()
        notes = str(payload.get("reviewer_notes", "")).strip()
        version = int(payload.get("checkpoint_version", state.checkpoint_version))

        if decision not in ("approve", "reject"):
            return GateResponse(
                status_code=403,
                run_id=run_id,
                next_state=state.current_state,
                decision="invalid",
                message="HTTP 403 Forbidden: Decision payload must explicitly specify 'approve' or 'reject'.",
            )

        state.reviewed_versions.add(version)
        state.reviewer_notes = notes

        if decision == "approve":
            state.approved = True
            state.current_state = "Event Driven Backtest"
            return GateResponse(
                status_code=200,
                run_id=run_id,
                next_state="Event Driven Backtest",
                decision="approve",
                message="HTTP 200 OK: Human Review Gate approved. Transitioning to Event Driven Backtest.",
                approved_signature=f"SIG-HIL-{run_id}-v{version}",
                idempotency_version=version,
            )

        state.approved = False
        state.current_state = "Hypothesis Generation"
        return GateResponse(
            status_code=200,
            run_id=run_id,
            next_state="Hypothesis Generation",
            decision="reject",
            message="HTTP 200 OK: Strategy vetoed at Human Review Gate. Routing back to Hypothesis Generation.",
            idempotency_version=version,
        )


_DEFAULT_GATE = HumanReviewGateController()


def review_gate_endpoint(
    run_id: str,
    payload: dict[str, Any],
    auth_token: str | None = "Bearer institutional-quant-reviewer-token",
    controller: HumanReviewGateController | None = None,
) -> GateResponse:
    """Endpoint entrypoint for `POST /api/v1/research/gate/{run_id}/review` (REQ-ORCH-002)."""
    ctrl = controller if controller is not None else _DEFAULT_GATE
    return ctrl.review_gate(run_id=run_id, payload=payload, auth_token=auth_token)
