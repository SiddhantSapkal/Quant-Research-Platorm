"""
Strategy configuration object: translates user-chosen settings into a
reproducible, serializable strategy definition.

This is intentionally a plain dataclass-like structure (not hard-coded
logic) so that the Strategy Builder UI can construct arbitrary strategies
from user input rather than picking from a fixed list of presets.
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class StrategyConfig:
    name: str
    universe: list[str]
    signal_type: str  # e.g. "momentum_topn", "zscore_mean_reversion", "ma_crossover", "rsi"
    signal_params: dict = field(default_factory=dict)
    long_only: bool = True
    position_sizing: str = "equal_weight"  # "equal_weight" | "signal_weighted"
    rebalance_frequency: str = "monthly"   # "daily" | "weekly" | "monthly"
    transaction_cost_bps: float = 10.0

    def summary(self) -> str:
        return (
            f"Strategy: {self.name}\n"
            f"Universe: {', '.join(self.universe)}\n"
            f"Signal: {self.signal_type} ({self.signal_params})\n"
            f"Long-only: {self.long_only}\n"
            f"Position sizing: {self.position_sizing}\n"
            f"Rebalance: {self.rebalance_frequency}\n"
            f"Transaction cost: {self.transaction_cost_bps} bps"
        )