# `quantagents` Documentation Suite — Autonomous Multi-Agent Quant Research System

Welcome to the institutional documentation suite for **`quantagents`**, an autonomous, state-gated multi-agent quantitative research system with a monotonic SQLite pre-registration ledger, a network-gapped AST execution sandbox, a human-in-the-loop review gate, and Combinatorial Purged Cross-Validation ($\text{CPCV}$) / Deflated Sharpe Ratio ($\text{DSR}$) falsification.

---

## Documentation Index

1. **[Research Whitepaper (`research-paper.md`)](research-paper.md)**  
   Mathematical derivations of Extreme Value Theory expected maximum Sharpe ratios ($\text{SR}_0^{*}$), higher-moment Probabilistic and Deflated Sharpe Ratios ($\text{PSR}/\text{DSR}$), 70-split Combinatorial Purged Cross-Validation Probability of Backtest Overfitting ($\text{PBO}$), GARCH(1,1) + Merton jump-diffusion synthetic failover, the Strategy Graveyard, and Critic Agent ablation results.
2. **[5-Part Technical Blog Post (`technical-blog-post.md`)](technical-blog-post.md)**  
   Practitioner deep dive into why unconstrained LLM trading swarms overfit noise, why deterministic LangGraph state machines replace conversational swarms, how the AST whitelist neutralizes code injection, and how the Critic Agent kills $98.8\%$ of false-positive anomalies.
3. **[System Architecture & Requirements Traceability (`architecture.md`)](architecture.md)**  
   Component architecture, sequence diagrams, and the traceability matrix mapping `REQ-ORCH-001`, `REQ-ORCH-002`, `REQ-SEC-001`, `REQ-SEC-002`, `REQ-QUANT-001`, and `REQ-QUANT-002` to production modules and tests.
4. **[Validation Methodology & BDD Acceptance Matrix (`validation-methodology.md`)](validation-methodology.md)**  
   Multiple-testing governance protocols, CPCV purging/embargo rules, and the 8-test BDD acceptance suite.
5. **[Operator & Researcher User Guide (`user-guide.md`)](user-guide.md)**  
   CLI usage (`quantagents run`, `quantagents ablate`), Python API quickstart, YAML configuration schema, and `--network none` Docker execution.
