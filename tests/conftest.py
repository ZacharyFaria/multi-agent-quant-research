"""Shared pytest fixtures for quantagents unit and BDD verification tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from api.routes.gate import HumanReviewGateController
from data.feed_manager import generate_garch_synthetic_data
from ledger.db_manager import PreRegistrationLedger


@pytest.fixture
def memory_ledger() -> PreRegistrationLedger:
    """Fresh in-memory SQLite pre-registration ledger."""
    return PreRegistrationLedger(":memory:")


@pytest.fixture
def gate_controller() -> HumanReviewGateController:
    """Fresh Human-in-the-Loop review gate controller."""
    return HumanReviewGateController()


@pytest.fixture
def sample_market_df() -> pd.DataFrame:
    """Deterministic 504-day GARCH(1,1) synthetic OHLCV dataset."""
    return generate_garch_synthetic_data(["SPY"], n_days=504, seed=42)
