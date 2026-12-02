"""
Crypto Futures Trading Bot - Updated Exit Logic, Strategy Coins & Live Available Balance
"""

import time
import logging
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("TradingBotConfig")

# ==============================================================================
# 1. DATA FETCH & MONITORING INTERVAL (~3 SECONDS)
# ==============================================================================
POLL_INTERVAL_SECONDS: float = 3.0
SIGNAL_TIMEFRAME: str = "15m"

# ==============================================================================
# 2. UPDATED STRATEGY_COINS MAPPING (7 STRATEGIES, 19 STRATEGY-COIN PAIRS)
# ==============================================================================
STRATEGY_COINS: Dict[str, List[str]] = {
    "Supertrend + ADX": [
        "AVAX/USDT",
        "SOL/USDT",
        "ETH/USDT",
        "BTC/USDT",
    ],
    "VWAP + Volume": [
        "AVAX/USDT",
        "ETH/USDT",
        "LINK/USDT",
    ],
    "11 Fibonacci Pullback": [
        "ETH/USDT",
    ],
    "EMA 9/15 Crossover (Multi-Coin)": [
        "BTC/USDT",
        "ETH/USDT",
        "AVAX/USDT",
        "SOL/USDT",
        "SUI/USDT",
    ],
    "S/R Rejection + 15m L/S Plan": [
        "AVAX/USDT",
        "SOL/USDT",
    ],
    "S/R Rejection + 15m Auto": [
        "BTC/USDT",
        "ETH/USDT",
    ],
    "S/R Rejection + EMA 20/50": [
        "SOL/USDT",
        "LINK/USDT",
    ],
}

# ==============================================================================
# 3. UPDATED EXIT & PROFIT LOCK LOGIC
# ==============================================================================
DYNAMIC_SL_MAX_PEAK: float = 6.0          # Peak < $6 -> dynamic trail: peak_pnl - $10
PROFIT_PROTECTION_MIN_PEAK: float = 6.0   # Peak >= $6 and < $9 -> close if pullback <= +$1.00
PROFIT_PROTECTION_MAX_PEAK: float = 9.0
PROFIT_PROTECTION_FLOOR: float = 1.0

# Early profit lock tiers for Peak in [$9.00, $15.00):
# Tuple format: (min_peak_inclusive, max_peak_exclusive, pullback_trigger)
# On close, actual current PnL is recorded (no artificial fixed lock PnL override).
EARLY_LOCK_TIERS: List[Tuple[float, float, float]] = [
    (9.00, 10.00, 6.00),    # Cross > $9 -> drops to <= $6 -> close
    (10.00, 11.00, 7.00),   # Reaches >= $10 -> drops to <= $7 -> close
    (11.00, 12.00, 8.00),   # Reaches >= $11 -> drops to <= $8 -> close
    (12.00, 13.00, 10.00),  # Reaches >= $12 -> drops to <= $10 -> close
    (13.00, 14.75, 11.00),  # Reaches >= $13 -> drops to <= $11 -> close
    (14.75, 15.00, 12.00),  # Touches >= $14.75 -> drops to <= $12 -> close
]

UPPER_TRAIL_START_PEAK: float = 15.0
UPPER_TRAIL_TIER2_PEAK: float = 50.0
UPPER_TRAIL_DIFF_LOW: float = 4.0         # $15 <= peak <= $50 -> close if current_pnl <= peak_pnl - $4
UPPER_TRAIL_DIFF_HIGH: float = 5.0        # peak > $50 -> close if current_pnl <= peak_pnl - $5


class BalanceTracker:
    """
    Tracks initial/base balance, cumulative realized net profit, and live available balance.
    Whenever a trade closes and net_profit is realized, it is automatically added to
    available_balance (and can also reflect negative net_profit if a trade closes at a loss).
    """

    def __init__(self, initial_available_balance: float = 0.0) -> None:
        self.base_balance: float = float(initial_available_balance)
        self.available_balance: float = float(initial_available_balance)
        self.cumulative_net_profit: float = 0.0

    def sync_base_balance(self, exchange_available_balance: float) -> None:
        """Optionally syncs base balance with exchange balance while preserving tracked net profit."""
        self.base_balance = float(exchange_available_balance)
        self.available_balance = self.base_balance + self.cumulative_net_profit

    def apply_closed_trade_net_profit(self, net_profit: float) -> float:
        """
        Adds realized net_profit (after fees/funding if already included in net_profit)
        directly into available_balance and returns the updated available_balance.
        """
        realized = float(net_profit)
        self.cumulative_net_profit += realized
        self.available_balance += realized
        logger.info(
            "Net PnL applied: %+.2f | Cumulative Net Profit: %+.2f | Available Balance: %.2f",
            realized,
            self.cumulative_net_profit,
            self.available_balance,
        )
        return self.available_balance

    def get_snapshot(self) -> Dict[str, float]:
        return {
            "base_balance": round(self.base_balance, 2),
            "cumulative_net_profit": round(self.cumulative_net_profit, 2),
            "available_balance": round(self.available_balance, 2),
        }


def compute_dynamic_sl(peak_pnl: float, base_sl: float = -10.0) -> float:
    """
    For Peak < $6: trailing stop moves up as peak_pnl - $10, never worse than base_sl (-$10).
    """
    return max(base_sl, peak_pnl - 10.0)


def evaluate_exit_condition(
    current_pnl: float,
    peak_pnl: float,
    crossed_nine: bool = False,
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Evaluates whether an open trade should close based on the 3 updated exit rules.

    Returns:
        (should_close, reason, recorded_pnl)
        When closing on pullback/trail/profit protection, recorded_pnl is `current_pnl`
        (the actual profit/loss at the moment of closure).
    """
    effective_peak = max(peak_pnl, current_pnl)

    # Rule 3: Upper trailing for Peak >= $15.00
    if effective_peak >= UPPER_TRAIL_START_PEAK:
        trail_diff = UPPER_TRAIL_DIFF_HIGH if effective_peak > UPPER_TRAIL_TIER2_PEAK else UPPER_TRAIL_DIFF_LOW
        trail_trigger = effective_peak - trail_diff
        if current_pnl <= trail_trigger:
            tier_label = ">$50 ($5 trail)" if effective_peak > UPPER_TRAIL_TIER2_PEAK else "$15-$50 ($4 trail)"
            return True, f"UPPER_TRAIL_{tier_label}: peak={effective_peak:.2f}, trigger={trail_trigger:.2f}", current_pnl
        return False, None, None

    # Rule 2: Early Profit Lock for Peak in [$9.00, $15.00)
    if effective_peak >= 9.00:
        for min_p, max_p, trigger_pnl in EARLY_LOCK_TIERS:
            if min_p <= effective_peak < max_p:
                if min_p == 9.00 and not crossed_nine and effective_peak == 9.00:
                    return False, None, None
                if current_pnl <= trigger_pnl:
                    return (
                        True,
                        f"EARLY_LOCK [{min_p:.2f}-{max_p:.2f}): peak={effective_peak:.2f}, trigger={trigger_pnl:.2f}",
                        current_pnl,
                    )
                return False, None, None

    # Rule 1B: Profit Protection Zone for Peak in [$6.00, $9.00)
    if PROFIT_PROTECTION_MIN_PEAK <= effective_peak < PROFIT_PROTECTION_MAX_PEAK:
        if current_pnl <= PROFIT_PROTECTION_FLOOR:
            return (
                True,
                f"PROFIT_PROTECTION [6-9): peak={effective_peak:.2f}, floor={PROFIT_PROTECTION_FLOOR:.2f}",
                current_pnl,
            )
        return False, None, None

    # Rule 1A: Dynamic SL for Peak < $6.00
    dyn_sl = compute_dynamic_sl(effective_peak)
    if current_pnl <= dyn_sl:
        return True, f"DYNAMIC_SL (<$6): peak={effective_peak:.2f}, sl={dyn_sl:.2f}", current_pnl

    return False, None, None


if __name__ == "__main__":
    tracker = BalanceTracker(initial_available_balance=200.0)
    tracker.apply_closed_trade_net_profit(8.50)
    logger.info("Loaded %d strategies and %d strategy-coin pairs.", len(STRATEGY_COINS), sum(len(v) for v in STRATEGY_COINS.values()))
    logger.info("Poll interval: %.1fs | Timeframe: %s | Snapshot: %s", POLL_INTERVAL_SECONDS, SIGNAL_TIMEFRAME, tracker.get_snapshot())
