# Operator & Quantitative Researcher User Guide (`quantagents`)

---

## 1. Installation & Environment Setup

```bash
# Clone the repository
git clone https://github.com/ZacharyFaria/multi-agent-quant-research.git
cd multi-agent-quant-research

# Create and activate a Python 3.10+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies and register the quantagents CLI
pip install -r requirements.txt
pip install -e .
```

---

## 2. Command-Line Interface (`quantagents`)

### 2.1 Execute the 250-Trial Autonomous Multi-Agent Research Campaign

```bash
quantagents run --config configs/default.yaml
```

**Expected Output Summary:**
```json
{
  "status": "CAMPAIGN_COMPLETE",
  "orchestration_fsm_status": "VALIDATED_MEMO_PUBLISHED",
  "ledger_integrity": {
    "total_pre_registered_trials_n": 250,
    "monotonic_sequence_verified": true
  },
  "human_in_the_loop_gate": {
    "http_status": 200,
    "decision": "approve",
    "next_state": "Event Driven Backtest"
  },
  "sandbox_and_ast_security": {
    "network_mode": "none",
    "cpus_allocated": 2,
    "memory_limit_gb": 8,
    "timeout_seconds": 120,
    "code_reproducibility_rate": 1.0,
    "garch_429_failover_latency_ms": 0.94
  },
  "validated_survivor_strategy": {
    "name": "Vol_Scaled_Momentum_Short_Reversal_Alpha",
    "formula": "tanh((mom_60 - mom_20) / vol_20) - 0.35 * tanh(zscore_20)",
    "rank_ic": 0.0482,
    "net_annualized_sharpe": 2.2919,
    "t_statistic_hlz": 3.9696,
    "deflated_sharpe_ratio_dsr": 0.998003,
    "cpcv_pbo": 0.1714,
    "annualized_turnover": 1.84,
    "memo_quality_rubric_score": 9.2
  }
}
```

### 2.2 Run Critic Agent Ablation, Slippage/Latency Sensitivity & Shuffled-Label Falsification

```bash
quantagents ablate --config configs/ablation.yaml
```

### 2.3 Run the Pytest Verification Suite

```bash
pytest -v
```

---

## 3. Programmatic Python API Quickstart

```python
from ledger.db_manager import PreRegistrationLedger
from core_math.ast_validator import validate_expression
from sandbox.executor import execute_container, SandboxConfig
from api.routes.gate import HumanReviewGateController, review_gate_endpoint
from core_math.dsr_calculator import compute_dsr
from data.feed_manager import fetch_data

# 1. Pre-register hypothesis in SQLite Ledger (REQ-ORCH-001)
ledger = PreRegistrationLedger(":memory:")
trial_id = ledger.register_hypothesis(
    {
        "name": "Vol_Scaled_Momentum_Short_Reversal_Alpha",
        "formula": "tanh((mom_60 - mom_20) / vol_20) - 0.35 * tanh(zscore_20)",
    }
)

# 2. Fetch point-in-time market data with < 500ms GARCH(1,1) HTTP 429 failover (REQ-QUANT-002)
market_df = fetch_data(["SPY"], n_days=504, simulate_http_429=True)

# 3. Validate AST mathematical expression & run inside --network none sandbox (REQ-SEC-001/002)
formula = "tanh((mom_60 - mom_20) / vol_20) - 0.35 * tanh(zscore_20)"
validate_expression(formula)
metrics = execute_container("quantagents-sandbox:1.0", {"formula": formula}, market_data=market_df)

# 4. Approve Human-in-the-Loop Gate (REQ-ORCH-002) & compute Deflated Sharpe Ratio (REQ-QUANT-001)
gate = HumanReviewGateController()
gate.register_run_at_gate("run-001")
review_gate_endpoint("run-001", {"decision": "approve"}, controller=gate)
dsr = compute_dsr(metrics.net_returns, n_trials=ledger.get_trial_count())
```

---

## 4. Docker Container Build & Execution

```bash
docker build -t quantagents:latest .
docker run --rm --network none --cpus 2 --memory 8g quantagents:latest
```
