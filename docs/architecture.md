# System Architecture & Requirements Traceability Specification (`quantagents`)

---

## 1. End-to-End Orchestration & Security Architecture

```mermaid
flowchart TB
    User["Quant Researcher / Reviewer"]
    Gate["Human Review Gate API (api/routes/gate.py)"]
    Orch["LangGraph FSM Orchestrator (agents/orchestrator.py)"]
    Ledger[("SQLite Pre-Registration Ledger (ledger/db_manager.py)")]
    AST["AST Whitelist Validator (core_math/ast_validator.py)"]
    Sandbox["Network-Gapped Docker Sandbox (sandbox/executor.py)"]
    Feed["Point-in-Time Feed + GARCH(1,1) Failover (data/feed_manager.py)"]
    Critic["Critic Agent: DSR & CPCV PBO (core_math/dsr_calculator.py)"]

    User -->|"1. Start Campaign"| Orch
    Orch -->|"2. Atomic INSERT (Trial N++)"| Ledger
    Orch -->|"3. Parse Formula Whitelist"| AST
    AST -->|"4. Execute (--network none, 2 CPU, 8GB, 120s)"| Sandbox
    Feed -->|"Read-Only OHLCV (<500ms 429 Failover)"| Sandbox
    Sandbox -->|"5. Phase 1 IC & Metrics"| Orch
    Orch -->|"6. Suspend at Phase 1 Passed"| Gate
    User -->|"7. POST /review (Approve Token)"| Gate
    Gate -->|"8. Resume Phase 3 Event-Driven"| Critic
    Ledger -->|"Global Trial Count N"| Critic
    Critic -->|"9. DSR > 0.95 & PBO < 20% -> Publish Memo"| User
```

---

## 2. Requirements-to-Code Traceability Matrix

| Requirement ID | Priority | Target Module & I/O Contract | Defensive Guardrail Enforced | Verification Test |
| :--- | :---: | :--- | :--- | :--- |
| **`REQ-ORCH-001`** | **P0** | [`ledger/db_manager.py`](../ledger/db_manager.py) — `register_hypothesis(thesis: dict) -> uuid4` | Atomic SQLite `INSERT` increments global trial count $N$ by 1; raises `LedgerMonotonicityError` on any attempt to reset or decrement $N$. | `tests/test_orchestration_and_security.py::test_req_orch_001_atomic_ledger_insert_and_monotonic_trial_count` |
| **`REQ-ORCH-002`** | **P1** | [`api/routes/gate.py`](../api/routes/gate.py) — `POST /api/v1/research/gate/{run_id}/review -> HTTP 200 or 403` | Suspends execution at `'Phase 1 Vectorized Screening Passed'`; raises `GateAuthorizationError` if transition to `'Event Driven Backtest'` is attempted without valid token and `'approve'` payload. | `tests/test_orchestration_and_security.py::test_req_orch_002_human_review_gate_suspends_and_requires_authenticated_approval` |
| **`REQ-SEC-001`** | **P0** | [`sandbox/executor.py`](../sandbox/executor.py) — `execute_container(image_id: str, payload: dict) -> ExecutionMetrics` | Enforces `--network none`, 2 CPU cores, 8 GB RAM, read-only volume mounts, and 120s `SIGKILL` timeout (`HTTP 508`); outbound network calls raise `NetworkUnreachableError`. | `tests/test_orchestration_and_security.py::test_req_sec_001_network_gapped_docker_sandbox_and_resource_guardrails` |
| **`REQ-SEC-002`** | **P0** | [`core_math/ast_validator.py`](../core_math/ast_validator.py) — `validate_expression(formula: str) -> bool` | Parses formulas via Python `ast` whitelist; never calls `eval()` or `exec()`; rejects `import os` or `os.system()` with `ASTValidationError` (`HTTP 422`). | `tests/test_orchestration_and_security.py::test_req_sec_002_ast_parser_whitelist_and_injection_rejection` |
| **`REQ-QUANT-001`** | **P0** | [`core_math/dsr_calculator.py`](../core_math/dsr_calculator.py) — `compute_dsr(returns_series: pd.Series, n_trials: int) -> float` | Computes Probabilistic Sharpe Ratio incorporating skewness and kurtosis against EVT expected max Sharpe $\text{SR}_0^{*}(N)$; rejects strategies with $\text{DSR} < 0.95$. | `tests/test_quant_validation_and_pipeline.py::test_req_quant_001_deflated_sharpe_ratio_rejects_spurious_sharpe_1_8_at_n_1000` |
| **`REQ-QUANT-002`** | **P1** | [`data/feed_manager.py`](../data/feed_manager.py) — `fetch_data(symbols: List[str]) -> pd.DataFrame` | Intercepts `HTTP 429` rate-limit errors internally and switches to local GARCH(1,1) + Merton jump-diffusion synthetic data within $500\text{ ms}$ ($\sim 0.94\text{ ms}$). | `tests/test_quant_validation_and_pipeline.py::test_req_quant_002_http_429_garch_synthetic_failover_under_500ms` |

---

## 3. Sequence Diagram of Synchronous & Asynchronous State Transitions

```mermaid
sequenceDiagram
    participant User as Quant Analyst
    participant API as Gate & REST API
    participant Orch as LangGraph Orchestrator
    participant Ledger as SQLite Ledger
    participant Sand as AST Docker Sandbox
    participant Critic as Critic Agent (T=0.0)

    User->>+API: POST /api/v1/research/start
    API->>+Orch: Init ResearchRunState
    Orch->>+Ledger: register_hypothesis(thesis)
    Ledger-->>-Orch: UUID4 Trial ID (N = N + 1)
    Orch->>+Sand: execute_container(image_id, AST_payload)
    Sand-->>-Orch: ExecutionMetrics (Rank IC, Net Returns)
    Orch-->>API: Suspended at "Human Review Gate"
    User->>+API: POST /api/v1/research/gate/{run_id}/review (approve)
    API->>+Orch: Resume -> "Event Driven Backtest"
    Orch->>+Critic: compute_dsr(returns, N) & compute_pbo_cpcv(matrix)
    Critic-->>-Orch: DSR = 0.9980, PBO = 17.14%, t = 3.97
    Orch-->>-API: VALIDATED_MEMO_PUBLISHED
    API-->>-User: HTTP 200 OK (Audited Research Memo)
```
