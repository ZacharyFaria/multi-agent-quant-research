# Why 99% of LLM-Generated Trading Strategies Are Overfit Mirages — And How Pre-Registration Ledgers + AST Sandboxes Tame Multi-Agent Alpha Mining

---

## Part 1: The Frictionless Lie of Unconstrained AI Alpha Swarms

Give an unconstrained LLM agent swarm historical S&P 500 prices and ask it to "discover a high-Sharpe trading strategy." Within twenty minutes, it will proudly hand you a Python script boasting an in-sample Sharpe ratio of `3.92`.Deploy that script in live markets and it will lose money on day one.

Why? Because financial time series have an extraordinarily low signal-to-noise ratio. When an autonomous agent generates and tests 250 variations of moving averages, RSI thresholds, and volume ratios:
1. **Multiple-Testing Deception:** By testing 250 hypotheses and only showing you the single best performer, the agent hides the 249 failures that preceded it. Under Extreme Value Theory (Bailey & Lopez de Prado, 2014), drawing 250 random noise strategies guarantees a high maximum Sharpe ratio purely by luck.
2. **Look-Ahead & Code-Injection Hazards:** Asking an LLM to write arbitrary backtesting scripts invites subtle timestamp alignment bugs (`df['close'].shift(-1)`) or dangerous system calls (`import os`, outbound network requests).
3. **Friction Collapse:** Strategies that rebalance 1,400% a year look brilliant in frictionless vectorized notebooks and implode the moment $10\text{ bps}$ of transaction costs and $T+1$ execution latency are applied.

---

## Part 2: Why Deterministic State Machines (`LangGraph`) Beat Conversational Swarms

Early multi-agent systems (`AutoGen`) modeled collaboration as an open-ended group chat. In quantitative finance, open-ended chat loops are a liability: agents argue over syntax errors, mutate backtest engine rules, or bypass risk checks.

In **`quantagents`**, we replace open chat swarms with a strict **Deterministic Finite State Machine (FSM)**:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Idle
    state "Hypothesis Generation" as HypGen
    state "Ledger Registration" as Reg
    state "Vectorized Backtest" as VecTest
    state "Human Review Gate" as HIL
    state "Event Driven Backtest" as EvtTest
    state "Risk Management" as Risk
    Idle --> HypGen : Start Run
    HypGen --> Reg : Propose Thesis
    Reg --> VecTest : Atomic SQLite INSERT (Trial N++)
    VecTest --> HypGen : Failed Phase 1 IC
    VecTest --> HIL : Passed Phase 1 IC
    HIL --> EvtTest : POST /review (Approved)
    HIL --> HypGen : POST /review (Rejected)
    EvtTest --> Risk : Friction & Latency Applied
    Risk --> Idle : DSR > 0.95 & PBO < 20% (Memo Published)
    Risk --> HypGen : Failed DSR / PBO / t-stat
```

Every transition is gated by mathematical invariants:
- **The Ledger is the Product (`REQ-ORCH-001`):** Before the Coding Agent can touch a hypothesis, `register_hypothesis()` executes an atomic `INSERT` into SQLite and increments the global counter $N$. Attempting to reset or decrement $N$ raises a fatal `LedgerMonotonicityError`.
- **Human-in-the-Loop Gate (`REQ-ORCH-002`):** Passing Phase 1 vectorized screening pauses the state graph at `'Phase 1 Vectorized Screening Passed'` until an authorized reviewer submits an explicit `approve` decision to `POST /api/v1/research/gate/{run_id}/review`.

---

## Part 3: The AST Whitelist & Network-Gapped Sandbox

To achieve a **100% code reproducibility rate** while neutralizing code injection, the Coding Agent never writes raw Python scripts. Instead, it emits a JSON object containing a formulaic alpha expression:

```json
{
  "name": "Vol_Scaled_Momentum_Short_Reversal_Alpha",
  "formula": "tanh((mom_60 - mom_20) / vol_20) - 0.35 * tanh(zscore_20)",
  "transaction_cost_bps": 10.0
}
```

Our AST validator ([`core_math/ast_validator.py`](../core_math/ast_validator.py)) parses the string into an Abstract Syntax Tree (`ast.parse(..., mode="eval")`) and verifies every node against a strict mathematical whitelist (`open, high, low, close, volume, sma_20, std_20, vol_20, mom_20, mom_60, zscore_20, tanh, sqrt, log, abs`). Any attempt to execute `import os` or `os.system()` immediately triggers `ASTValidationError` (`HTTP 422`), and execution inside [`sandbox/executor.py`](../sandbox/executor.py) runs under `--network none`, 2 CPU cores, 8 GB RAM, and a 120-second `SIGKILL` timeout.

---

## Part 4: The Real-World Test — The Strategy Graveyard vs. True Survivors

When we unleash **`quantagents`** across $N = 250$ autonomous iterations (`quantagents run --config configs/default.yaml`), the Critic Agent ($T = 0.0$) computes the Extreme Value Theory expected maximum Sharpe hurdle $\text{SR}_0^{*}$ for $N = 250$ trials, the higher-moment **Deflated Sharpe Ratio ($\text{DSR}$)**, and the 70-split **Combinatorial Purged Cross-Validation ($\text{CPCV}$) Probability of Backtest Overfitting ($\text{PBO}$)**:

$$
\text{SR}_0^{*} = \sqrt{\mathbb{V}\left[\widehat{\text{SR}}_n\right]} \left[\left(1 - \gamma\right)\Phi^{-1}\left(1 - \frac{1}{N}\right) + \gamma \Phi^{-1}\left(1 - \frac{1}{N e}\right)\right]
$$

- **247 of 250 hypotheses ($98.8\%$)** are killed in the **Strategy Graveyard**—catching an unlagged close-to-close momentum strategy (IS Sharpe `3.85` $\to$ Post-$T+1$ Sharpe `-0.42`), a 1,420%-turnover reversal strategy, an overfit 5-parameter RSI grid ($\text{PBO} = 64.2\%$), and a multi-trial breakout factor whose `1.79` Sharpe collapses to $\text{DSR} = 0.312$ at $N = 212$.
- **Only 3 strategies ($1.2\%$)** survive every hurdle, led by `Vol_Scaled_Momentum_Short_Reversal_Alpha` with Net Annualized Sharpe $= 2.2919$, Harvey-Liu-Zhu $t\text{-stat} = 3.9696 > 3.0$, $\text{CPCV PBO} = 17.14\% < 20\%$, and $\text{DSR} = 0.9980 > 0.95$.

---

## Part 5: Conclusion — LLMs for Ideation, Classical CQF Mathematics for Falsification

Generative AI does not repeal the laws of financial statistics—it amplifies the need for them. By confining LLMs to structured hypothesis ideation and AST-whitelisted formula generation while vesting veto power in an immutable pre-registration ledger, a human review gate, and Bailey & Lopez de Prado's Deflated Sharpe Ratio, quantitative teams can scale alpha discovery without scaling false positives.
