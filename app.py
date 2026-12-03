import csv
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import ccxt
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request

PKT_TZ = timezone(timedelta(hours=5), name="PKT")


def now_pkt() -> datetime:
    return datetime.now(PKT_TZ)


def fmt_pkt_dt(dt: datetime = None) -> str:
    return (dt or now_pkt()).strftime("%Y-%m-%d %H:%M:%S PKT")


def fmt_pkt_time(dt: datetime = None) -> str:
    return (dt or now_pkt()).strftime("%H:%M:%S")


def fmt_pkt_date(dt: datetime = None) -> str:
    return (dt or now_pkt()).strftime("%Y-%m-%d")


TIMEFRAME = "15m"
WARMUP_SECONDS = 600
STRATEGY_MAX_BALANCE = 3000.0
POSITION_MARGIN = 500.0
LEVERAGE = 15
NOTIONAL = POSITION_MARGIN * LEVERAGE
MAINT_MARGIN_BUFFER = 0.005

# ==============================================================================
# RISK, PROFIT LOCK & TRAILING EXIT PARAMETERS
# ==============================================================================
SL_DOLLARS = -10.0
BE_PROFIT_LOCK = 0.0

PROFIT_PROTECTION_MIN_PEAK = 6.0
PROFIT_PROTECTION_MAX_PEAK = 9.0
PROFIT_PROTECTION_FLOOR = 1.0

EARLY_LOCK_MIN_PEAK = 9.0
EARLY_LOCK_MAX_PEAK = 15.0

EARLY_LOCK_TIERS = [
    (9.00, 10.00, 6.00),
    (10.00, 11.00, 7.00),
    (11.00, 12.00, 8.00),
    (12.00, 13.00, 10.00),
    (13.00, 14.75, 11.00),
    (14.75, 15.00, 12.00),
]

UPPER_TRAIL_START_PEAK = 15.0
UPPER_TRAIL_TIER2_PEAK = 50.0
UPPER_TRAIL_DIFF_LOW = 4.0
UPPER_TRAIL_DIFF_HIGH = 5.0

POLL_INTERVAL_SECONDS = 3.0
WARMUP_SYNC_INTERVAL_SECONDS = 12.0

DAILY_MAX_LOSS = -50.0
MAX_OPEN_TRADES = 5
LOGS_ROOT_DIR = "strategy_logs_bybit"
STATE_FILE = "bot_state_bybit.json"

BYBIT_API_KEY = os.environ.get("BYBIT_API_KEY", "FXFY4eKAfSFbtLc4Vq").strip()
BYBIT_API_SECRET = os.environ.get("BYBIT_API_SECRET", "yVMwcvF6NPc4Ka9AAl0uLHeXdQQkwuLHyrYs").strip()
DEFAULT_SANDBOX = os.environ.get("BYBIT_SANDBOX", "true").strip().lower() in ("1", "true", "yes", "on")

# ==============================================================================
# STRATEGY_COINS (7 STRATEGIES, 19 STRATEGY-COIN PAIRS)
# ==============================================================================
STRATEGY_COINS = {
    "Supertrend + ADX": ["AVAX/USDT", "SOL/USDT", "ETH/USDT", "BTC/USDT"],
    "VWAP + Volume": ["AVAX/USDT", "ETH/USDT", "LINK/USDT"],
    "11 Fibonacci Pullback": ["ETH/USDT"],
    "EMA 9/15 Crossover (Multi-Coin)": ["BTC/USDT", "ETH/USDT", "AVAX/USDT", "SOL/USDT"],
    "S/R Rejection + 15m L/S Plan": ["AVAX/USDT", "SOL/USDT"],
    "S/R Rejection + 15m Auto": ["BTC/USDT", "ETH/USDT"],
    "S/R Rejection + EMA 20/50": ["SOL/USDT", "LINK/USDT"],
}

TRADE_CSV_COLUMNS = [
    "timestamp_pkt", "mode", "strategy", "coin", "side",
    "entry_price", "sl_price", "liq_price", "exit_price", "peak_pnl",
    "trail_active", "pnl_dollars", "reason", "close_bucket", "order_id",
]

SVG_LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <rect x="4" y="4" width="56" height="56" rx="12" fill="#111827" stroke="#38bdf8" stroke-width="3"/>
  <polyline points="13,44 25,32 35,37 51,19" fill="none" stroke="#22c55e" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="51,19 42,20 49,28" fill="#22c55e"/>
  <circle cx="13" cy="44" r="4.5" fill="#38bdf8"/>
</svg>"""


def safe_slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_") or "strategy"


def normalize_coin_key(raw_sym: str) -> str:
    s = str(raw_sym or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[0]
    if "/" not in s and s.endswith("USDT"):
        s = f"{s[:-4]}/USDT"
    return s


def estimate_liq_price(entry_price: float, side: str, leverage: float = LEVERAGE) -> float:
    move_ratio = max(0.001, (1.0 / leverage) - MAINT_MARGIN_BUFFER)
    if side == "LONG":
        return max(0.0, entry_price * (1.0 - move_ratio))
    return entry_price * (1.0 + move_ratio)


def target_pnl_to_price(entry_price: float, side: str, target_pnl: float) -> float:
    e = float(entry_price)
    ratio = float(target_pnl) / NOTIONAL
    if side == "LONG":
        return max(1e-8, e * (1.0 + ratio))
    return max(1e-8, e * (1.0 - ratio))


def is_price_liquidated(side: str, mark_price: float, liq_price: float, pnl: float) -> bool:
    if pnl <= -POSITION_MARGIN:
        return True
    return (mark_price <= liq_price) if side == "LONG" else (mark_price >= liq_price)


def compute_dynamic_sl(peak_pnl: float) -> float:
    return max(SL_DOLLARS, float(peak_pnl) - 10.0)


def evaluate_exit_rules(peak_pnl: float, current_pnl: float, crossed_nine: bool = False):
    eff_peak = max(float(peak_pnl), float(current_pnl))
    curr = float(current_pnl)

    if eff_peak >= UPPER_TRAIL_START_PEAK:
        diff = UPPER_TRAIL_DIFF_HIGH if eff_peak > UPPER_TRAIL_TIER2_PEAK else UPPER_TRAIL_DIFF_LOW
        trigger = eff_peak - diff
        tier_txt = ">$50 (-$5)" if eff_peak > UPPER_TRAIL_TIER2_PEAK else "$15-$50 (-$4)"
        label = f"Trail {tier_txt} (< +${trigger:.2f})"
        if curr <= trigger:
            reason = f"Upper Trail {tier_txt} (Peak +${eff_peak:.2f} -> Pullback <= +${trigger:.2f}, Actual +${curr:.2f})"
            return trigger, label, True, reason, "TRAIL"
        return trigger, label, False, None, "TRAIL"

    if eff_peak >= EARLY_LOCK_MIN_PEAK:
        for lo, hi, trig in EARLY_LOCK_TIERS:
            if lo <= eff_peak < hi:
                label = f"Early Lock <= +${trig:.2f} (Tier ${lo:.2f}-${hi:.2f})"
                if lo == 9.00 and not crossed_nine and eff_peak == 9.00:
                    return trig, label, False, None, "EARLY_LOCK"
                if curr <= trig:
                    reason = f"Early Profit Lock [{lo:.2f}-{hi:.2f}) (Peak +${eff_peak:.2f} -> Pullback <= +${trig:.2f}, Actual +${curr:.2f})"
                    return trig, label, True, reason, "EARLY_LOCK"
                return trig, label, False, None, "EARLY_LOCK"

    if PROFIT_PROTECTION_MIN_PEAK <= eff_peak < PROFIT_PROTECTION_MAX_PEAK:
        trig = PROFIT_PROTECTION_FLOOR
        label = f"Profit Lock <= +${trig:.2f} (Peak $6-$9)"
        if curr <= trig:
            reason = f"Profit Protection [$6-$9) (Peak +${eff_peak:.2f} -> Pullback <= +${trig:.2f}, Actual +${curr:.2f})"
            return trig, label, True, reason, "PROFIT_LOCK"
        return trig, label, False, None, "PROFIT_LOCK"

    dyn_sl = compute_dynamic_sl(eff_peak)
    label = f"Dyn SL ${dyn_sl:+.2f}"
    if curr <= dyn_sl:
        reason = f"Dynamic SL (Peak +${eff_peak:.2f} -> PnL <= ${dyn_sl:+.2f}, Actual ${curr:+.2f})"
        return dyn_sl, label, True, reason, "DYNAMIC_SL"
    return dyn_sl, label, False, None, "DYNAMIC_SL"


def classify_close_bucket(pnl: float, reason: str) -> str:
    r = str(reason or "")
    if r.startswith("LIQUIDATED"):
        return "LOSS"
    if r.startswith("Breakeven") or r.startswith("BE "):
        return "BE"
    if pnl > 0:
        return "WIN"
    if pnl < 0:
        return "LOSS"
    return "BE"


class StrategyLogManager:
    def __init__(self, base_dir: str = LOGS_ROOT_DIR):
        self.base_dir = base_dir
        self.lock = threading.Lock()
        os.makedirs(self.base_dir, exist_ok=True)

    def ensure_strategy_dir(self, strategy_name: str) -> str:
        s_dir = os.path.join(self.base_dir, safe_slug(strategy_name))
        os.makedirs(s_dir, exist_ok=True)
        return s_dir

    def write_event(self, strategy_name: str, message: str):
        slug = safe_slug(strategy_name)
        s_dir = self.ensure_strategy_dir(strategy_name)
        path = os.path.join(s_dir, f"{slug}_events.log")
        line = f"[{fmt_pkt_dt()}] [{strategy_name}] {message}\n"
        with self.lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)

    def record_trade(
        self, strategy_name, mode, coin, side, entry_price, sl_price,
        liq_price, exit_price, peak_pnl, trail_active, pnl_dollars,
        reason, close_bucket, order_id=""
    ):
        slug = safe_slug(strategy_name)
        s_dir = self.ensure_strategy_dir(strategy_name)
        csv_path = os.path.join(s_dir, f"{slug}_trades.csv")
        row = {
            "timestamp_pkt": fmt_pkt_dt(),
            "mode": mode,
            "strategy": strategy_name,
            "coin": coin,
            "side": side,
            "entry_price": f"{entry_price:.6f}",
            "sl_price": f"{sl_price:.6f}",
            "liq_price": f"{liq_price:.6f}",
            "exit_price": f"{exit_price:.6f}",
            "peak_pnl": f"{peak_pnl:+.2f}",
            "trail_active": str(trail_active),
            "pnl_dollars": f"{pnl_dollars:+.2f}",
            "reason": reason,
            "close_bucket": close_bucket,
            "order_id": str(order_id or ""),
        }
        with self.lock:
            exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=TRADE_CSV_COLUMNS)
                if not exists:
                    w.writeheader()
                w.writerow(row)


def resolve_symbol(exchange: ccxt.Exchange, raw_symbol: str) -> str:
    if not getattr(exchange, "markets", None):
        exchange.load_markets()
    cleaned = raw_symbol.strip().upper()
    if "/" not in cleaned:
        cleaned = f"{cleaned}/USDT"
    candidates = [cleaned]
    if cleaned.endswith("/USDT"):
        base = cleaned.split("/", 1)[0]
        candidates.extend([
            f"{cleaned}:USDT",
            f"S{base}/SUSDT",
            f"S{base}/SUSDT:SUSDT",
            f"{base}USDT",
        ])
    for cand in candidates:
        if cand in exchange.markets:
            return cand
    raise ValueError(f"Symbol not found on Bybit: {raw_symbol}")


def compute_supertrend_adx(df: pd.DataFrame, atr_period=10, multiplier=3.0, adx_period=14) -> pd.DataFrame:
    out = df.copy()
    h, l, c = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False).mean()
    hl2 = (h + l) / 2.0
    ub, lb = (hl2 + multiplier * atr).copy(), (hl2 - multiplier * atr).copy()
    st = pd.Series(index=out.index, dtype=float)
    d = pd.Series(index=out.index, dtype=int)
    for i in range(len(out)):
        if i == 0:
            d.iloc[i], st.iloc[i] = 1, lb.iloc[i]
            continue
        ub.iloc[i] = ub.iloc[i] if (ub.iloc[i] < ub.iloc[i - 1] or c.iloc[i - 1] > ub.iloc[i - 1]) else ub.iloc[i - 1]
        lb.iloc[i] = lb.iloc[i] if (lb.iloc[i] > lb.iloc[i - 1] or c.iloc[i - 1] < lb.iloc[i - 1]) else lb.iloc[i - 1]
        d.iloc[i] = (-1 if c.iloc[i] < lb.iloc[i] else 1) if d.iloc[i - 1] == 1 else (1 if c.iloc[i] > ub.iloc[i] else -1)
        st.iloc[i] = lb.iloc[i] if d.iloc[i] == 1 else ub.iloc[i]
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_a = tr.ewm(alpha=1.0 / adx_period, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_a
    mdi = 100.0 * pd.Series(mdm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_a
    dx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0)
    out["supertrend"], out["st_dir"], out["adx"] = st, d, dx.ewm(alpha=1.0 / adx_period, adjust=False).mean()
    return out


def compute_vwap_volume(df: pd.DataFrame, vol_period=20, vol_mult=1.3) -> pd.DataFrame:
    out = df.copy()
    h, l, c, v = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float), out["volume"].astype(float)
    tp = (h + l + c) / 3.0
    day_key = pd.to_datetime(out["dt"]).dt.strftime("%Y-%m-%d") if "dt" in out.columns else pd.Series("all", index=out.index)
    vwap = ((tp * v).groupby(day_key).cumsum() / v.groupby(day_key).cumsum().replace(0, np.nan)).ffill().fillna(c)
    vol_ratio = (v / v.rolling(vol_period, min_periods=1).mean().replace(0, np.nan)).fillna(0.0)
    vol_ok = vol_ratio >= vol_mult
    out["vwap"] = vwap
    out["vwap_bias"] = np.where(c > vwap, 1, np.where(c < vwap, -1, 0))
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    out["signal_dir"] = np.where((c > vwap) & vol_ok, 1, np.where((c < vwap) & vol_ok, -1, 0))
    return out


def compute_fibonacci_pullback(df: pd.DataFrame, lookback=30, trend_ema_period=50) -> pd.DataFrame:
    out = df.copy()
    h, l, c = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float)
    ema = c.ewm(span=trend_ema_period, adjust=False).mean()
    sh, sl = h.rolling(lookback, min_periods=5).max(), l.rolling(lookback, min_periods=5).min()
    span = (sh - sl).replace(0, np.nan)
    f382u, f500u, f618u = sh - 0.382 * span, sh - 0.500 * span, sh - 0.618 * span
    f382d, f500d, f618d = sl + 0.382 * span, sl + 0.500 * span, sl + 0.618 * span
    up_z = (l <= f382u) & (c >= f618u)
    dn_z = (h >= f382d) & (c <= f618d)
    out["ema"] = ema.fillna(c)
    out["fib_618"] = pd.Series(np.where(c > ema, f618u, f618d), index=out.index).ffill().fillna(c)
    out["trend_dir"] = np.where(c > ema, 1, np.where(c < ema, -1, 0))
    out["signal_dir"] = np.where((c > ema) & (up_z | up_z.shift(1).fillna(False)) & (c > f500u), 1, np.where((c < ema) & (dn_z | dn_z.shift(1).fillna(False)) & (c < f500d), -1, 0))
    return out


def compute_ema_9_15(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["close"].astype(float)
    out["ema_9"] = c.ewm(span=9, adjust=False).mean()
    out["ema_15"] = c.ewm(span=15, adjust=False).mean()
    out["cross_up"] = (out["ema_9"] > out["ema_15"]) & (out["ema_9"].shift(1) <= out["ema_15"].shift(1))
    out["cross_down"] = (out["ema_9"] < out["ema_15"]) & (out["ema_9"].shift(1) >= out["ema_15"].shift(1))
    out["signal_dir"] = np.where(out["cross_up"], 1, np.where(out["cross_down"], -1, 0))
    return out


def _build_sr_zones(df: pd.DataFrame, atr_period: int = 14, swing_w: int = 3):
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / atr_period, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()

    price = float(c.iloc[-1])
    atr = max(float(atr_s.iloc[-1]), price * 0.001)
    e20 = float(ema20.iloc[-1])
    e50 = float(ema50.iloc[-1])

    if price > e20 > e50:
        bias = "BULLISH"
    elif price < e20 < e50:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    raw_res, raw_sup = [], []
    n = len(df)
    for i in range(swing_w, n - swing_w - 1):
        wh = h.iloc[i - swing_w : i + swing_w + 1]
        wl = l.iloc[i - swing_w : i + swing_w + 1]
        if float(h.iloc[i]) >= float(wh.max()):
            raw_res.append(float(h.iloc[i]))
        if float(l.iloc[i]) <= float(wl.min()):
            raw_sup.append(float(l.iloc[i]))

    def cluster_levels(levels, above: bool):
        filtered = sorted([lv for lv in levels if (lv >= price - 0.1 * atr if above else lv <= price + 0.1 * atr)], reverse=not above)
        zones = []
        for lv in filtered:
            if not zones or abs(lv - zones[-1]["mid"]) > 0.35 * atr:
                zones.append({"low": lv - 0.15 * atr, "high": lv + 0.15 * atr, "mid": lv})
            else:
                z = zones[-1]
                z["low"] = min(z["low"], lv - 0.15 * atr)
                z["high"] = max(z["high"], lv + 0.15 * atr)
                z["mid"] = (z["low"] + z["high"]) / 2.0
        return zones

    resistances = cluster_levels(raw_res, above=True)
    supports = cluster_levels(raw_sup, above=False)
    bar = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    return {
        "price": price, "atr": atr, "ema20": e20, "ema50": e50,
        "bias": bias, "resistances": resistances, "supports": supports, "bar": bar, "o": o,
    }


def compute_sr_rejection_plan(df: pd.DataFrame, strategy_variant: str = "app15m") -> dict:
    ctx = _build_sr_zones(df)
    p = ctx["price"]
    atr = ctx["atr"]
    bar = ctx["bar"]
    bias = ctx["bias"]
    sig = "NONE"
    zone_txt = "None"
    status_txt = "NO SETUP"

    if bias == "BEARISH" and ctx["resistances"]:
        z = ctx["resistances"][0]
        lo, hi = z["low"] - 0.12 * atr, z["high"] + 0.12 * atr
        zone_txt = f"Res {z['mid']:.4f}"
        reject = float(bar["high"]) >= lo and float(bar["close"]) < float(bar["open"]) and float(bar["close"]) < z["mid"]
        if strategy_variant == "main3":
            reject = reject and (float(bar["close"]) < ctx["ema20"])
        if lo <= p <= hi and reject:
            sig = "SHORT"
            status_txt = "CONFIRMED REJECTION"
        else:
            status_txt = "WAIT RETEST"
    elif bias == "BULLISH" and ctx["supports"]:
        z = ctx["supports"][0]
        lo, hi = z["low"] - 0.12 * atr, z["high"] + 0.12 * atr
        zone_txt = f"Sup {z['mid']:.4f}"
        reject = float(bar["low"]) <= hi and float(bar["close"]) > float(bar["open"]) and float(bar["close"]) > z["mid"]
        if strategy_variant == "main3":
            reject = reject and (float(bar["close"]) > ctx["ema20"])
        if lo <= p <= hi and reject:
            sig = "LONG"
            status_txt = "CONFIRMED REJECTION"
        else:
            status_txt = "WAIT RETEST"

    return {
        "price": p, "signal": sig, "bias": bias,
        "ema20": ctx["ema20"], "ema50": ctx["ema50"],
        "zone": zone_txt, "status_txt": status_txt,
    }


class FuturesBotEngine:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)
        self.state_path = os.path.join(base_dir, STATE_FILE)
        self.log_manager = StrategyLogManager(os.path.join(base_dir, LOGS_ROOT_DIR))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.running = False
        self.warmup_until = 0.0
        self.last_sync_mono = 0.0
        self.worker_thread = None

        self.sandbox_mode = DEFAULT_SANDBOX
        self.connected = False
        self.connection_status = "DISCONNECTED"
        self.bybit_exchange = self._build_bybit_exchange(self.sandbox_mode)
        self.markets_loaded = False
        self.configured_leverage_symbols = set()

        self.strategy_names = list(STRATEGY_COINS.keys())
        self.selected_strategy = self.strategy_names[0]
        self.strategy_states = {
            s: {
                "name": s, "coins": list(cs),
                "scanner_rows": {c: {"price": "-", "indicator": "-", "filter": "-", "signal": "NONE", "status": "IDLE", "updated": "-", "prev_dir": None} for c in cs},
                "open_positions": {}, "closed_trades": [], "realized_pnl": 0.0, "unrealized_pnl": 0.0, "liquidated_count": 0, "log_lines": [],
            }
            for s, cs in STRATEGY_COINS.items()
        }
        self._load_state()
        self.bybit_exchange = self._build_bybit_exchange(self.sandbox_mode)
        mode_lbl = "SANDBOX (DEMO)" if self.sandbox_mode else "LIVE"
        for s in self.strategy_names:
            self.append_log(f"Bybit {mode_lbl} Ready (PKT). Click Start to connect, sync orders during 10m warmup, and trade.", s)

    def _build_bybit_exchange(self, sandbox: bool):
        cfg = {
            "enableRateLimit": True,
            "timeout": 15000,
            "options": {
                "defaultType": "swap",
                "defaultSubType": "linear",
                "fetchMarkets": ["linear"],
            },
        }
        if BYBIT_API_KEY and BYBIT_API_SECRET:
            cfg["apiKey"] = BYBIT_API_KEY
            cfg["secret"] = BYBIT_API_SECRET
        ex = ccxt.bybit(cfg)
        if sandbox:
            try:
                if hasattr(ex, "enable_demo_trading"):
                    ex.enable_demo_trading(True)
                else:
                    ex.set_sandbox_mode(True)
            except Exception:
                try:
                    ex.set_sandbox_mode(True)
                except Exception:
                    pass
        return ex

    def set_sandbox_mode(self, sandbox: bool):
        with self.lock:
            if self.running:
                return {"ok": False, "error": "Stop the bot before switching Sandbox/Live mode."}
            self.sandbox_mode = bool(sandbox)
            self.connected = False
            self.connection_status = "DISCONNECTED"
            self.markets_loaded = False
            self.configured_leverage_symbols.clear()
            self.bybit_exchange = self._build_bybit_exchange(self.sandbox_mode)
            self._save_state_locked()
        lbl = "SANDBOX (DEMO)" if self.sandbox_mode else "LIVE"
        for s in self.strategy_names:
            self.append_log(f"Switched Bybit mode to {lbl}.", s)
        return {"ok": True, "sandbox_mode": self.sandbox_mode}

    def connect_bybit(self) -> tuple:
        if not (BYBIT_API_KEY and BYBIT_API_SECRET):
            msg = "Missing BYBIT_API_KEY or BYBIT_API_SECRET."
            self.connected = False
            self.connection_status = "MISSING KEYS"
            return False, msg
        try:
            self.bybit_exchange.load_markets(params={"type": "swap"})
            self.markets_loaded = True
            self.bybit_exchange.fetch_balance(params={"type": "swap"})
            self.connected = True
            self.connection_status = "CONNECTED (BYBIT DEMO)" if self.sandbox_mode else "CONNECTED (BYBIT LIVE)"
            return True, self.connection_status
        except Exception as e:
            self.connected = False
            self.connection_status = f"CONN ERROR: {str(e)[:65]}"
            return False, str(e)

    def _ensure_markets_and_leverage(self, symbol: str):
        if not self.markets_loaded:
            self.bybit_exchange.load_markets(params={"type": "swap"})
            self.markets_loaded = True
        sym = resolve_symbol(self.bybit_exchange, symbol)
        if sym not in self.configured_leverage_symbols:
            try:
                self.bybit_exchange.set_leverage(LEVERAGE, sym)
            except Exception:
                pass
            self.configured_leverage_symbols.add(sym)
        return sym

    def _compute_order_amount(self, sym: str, price: float) -> float:
        raw_qty = NOTIONAL / max(float(price), 1e-8)
        amt = float(self.bybit_exchange.amount_to_precision(sym, raw_qty))
        market = self.bybit_exchange.markets.get(sym, {})
        min_amt = float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0.0)
        if min_amt > 0 and amt < min_amt:
            amt = float(self.bybit_exchange.amount_to_precision(sym, min_amt))
        return max(amt, 0.0)

    def _price_precision(self, sym: str, price: float) -> float:
        try:
            return float(self.bybit_exchange.price_to_precision(sym, price))
        except Exception:
            return round(float(price), 6)

    def _place_or_update_exchange_sl(self, sym: str, side: str, qty: float, sl_price: float, old_sl_order_id: str = "") -> str:
        if old_sl_order_id:
            try:
                self.bybit_exchange.cancel_order(old_sl_order_id, sym, params={"stop": True, "trigger": True})
            except Exception:
                try:
                    self.bybit_exchange.cancel_order(old_sl_order_id, sym)
                except Exception:
                    pass
        sl_trigger = self._price_precision(sym, sl_price)
        close_side = "sell" if side == "LONG" else "buy"
        params = {
            "stopPrice": sl_trigger,
            "triggerPrice": sl_trigger,
            "triggerBy": "MarkPrice",
            "reduceOnly": True,
            "tpslMode": "Full",
        }
        try:
            sl_order = self.bybit_exchange.create_order(
                symbol=sym,
                type="market",
                side=close_side,
                amount=qty,
                price=None,
                params=params,
            )
            return str(sl_order.get("id") or "")
        except Exception:
            return ""

    def _cancel_symbol_trigger_orders(self, sym: str):
        for extra in ({}, {"stop": True}):
            try:
                open_orders = self.bybit_exchange.fetch_open_orders(sym, params=extra)
                for o in open_orders or []:
                    oid = o.get("id")
                    if oid:
                        try:
                            self.bybit_exchange.cancel_order(oid, sym, params=extra)
                        except Exception:
                            pass
            except Exception:
                pass

    def _has_exchange_active_exposure(self, sym: str) -> tuple[bool, str]:
        try:
            positions = self.bybit_exchange.fetch_positions([sym])
            for p in positions or []:
                p_sym = str(p.get("symbol") or "")
                contracts = abs(float(p.get("contracts") or p.get("positionAmt") or 0.0))
                if contracts > 0 and (p_sym == sym or normalize_coin_key(p_sym) == normalize_coin_key(sym)):
                    return True, f"Existing Bybit position ({contracts} contracts)"
        except Exception as e:
            return True, f"Position check error: {str(e)[:60]}"

        for extra in ({}, {"stop": True}):
            try:
                open_orders = self.bybit_exchange.fetch_open_orders(sym, params=extra)
                if open_orders:
                    return True, f"Existing Bybit open order ({len(open_orders)} active)"
            except Exception:
                pass
        return False, ""

    def _global_coin_in_trade_locked(self, coin: str) -> tuple[bool, str]:
        target_key = normalize_coin_key(coin)
        for s_name, st in self.strategy_states.items():
            for open_c in st.get("open_positions", {}).keys():
                if normalize_coin_key(open_c) == target_key:
                    return True, s_name
        return False, ""

    def sync_bybit_positions_and_orders(self, source_label: str = "Warmup Sync"):
        if not self.connected:
            ok, _ = self.connect_bybit()
            if not ok:
                return
        try:
            raw_positions = self.bybit_exchange.fetch_positions()
        except Exception as e:
            self.append_log(f"[{source_label}] Bybit fetch_positions error: {str(e)[:110]}")
            return

        active_exchange_map = {}
        for p in raw_positions or []:
            contracts = abs(float(p.get("contracts") or p.get("positionAmt") or 0.0))
            if contracts <= 0:
                continue
            coin_key = normalize_coin_key(p.get("symbol", ""))
            side_raw = str(p.get("side") or "").lower()
            side = "LONG" if side_raw in ("long", "buy") else "SHORT"
            entry_p = float(p.get("entryPrice") or p.get("average") or 0.0)
            mark_p = float(p.get("markPrice") or entry_p)
            active_exchange_map[coin_key] = {
                "symbol": p.get("symbol"),
                "coin": coin_key,
                "side": side,
                "amount": contracts,
                "entry": entry_p,
                "mark": mark_p,
            }

        changed = False
        with self.lock:
            tracked_coins = {}
            for s_name, st in self.strategy_states.items():
                for c in list(st["open_positions"].keys()):
                    ck = normalize_coin_key(c)
                    tracked_coins[ck] = (s_name, c)

            # 1. Close local positions that are no longer open on Bitget
            for ck, (s_name, local_c) in tracked_coins.items():
                if ck not in active_exchange_map:
                    st = self.strategy_states[s_name]
                    pos = st["open_positions"].pop(local_c)
                    exit_p = float(pos.get("current_price") or pos.get("entry") or 0.0)
                    pnl = self._pnl(pos, exit_p)
                    self._close_locked(st, local_c, pos, exit_p, pnl, f"Synced Closed on Bybit ({source_label})")
                    changed = True

            # 2. Import unknown open Bitget positions into matching strategy so SL & exit rules manage them
            for ck, ex_pos in active_exchange_map.items():
                if ck not in tracked_coins and ex_pos["entry"] > 0:
                    target_strat = self.selected_strategy
                    for s_name, cs in STRATEGY_COINS.items():
                        if any(normalize_coin_key(x) == ck for x in cs):
                            target_strat = s_name
                            break
                    st = self.strategy_states[target_strat]
                    entry_p = ex_pos["entry"]
                    mark_p = ex_pos["mark"] or entry_p
                    side = ex_pos["side"]
                    sl_p = target_pnl_to_price(entry_p, side, SL_DOLLARS)
                    liq_p = estimate_liq_price(entry_p, side, LEVERAGE)
                    live_pnl = NOTIONAL * (((mark_p - entry_p) / entry_p) if side == "LONG" else ((entry_p - mark_p) / entry_p))
                    st["open_positions"][ck] = {
                        "strategy": safe_slug(target_strat)[:8].upper(),
                        "side": side,
                        "entry": entry_p,
                        "amount": ex_pos["amount"],
                        "symbol": ex_pos["symbol"],
                        "order_id": "SYNCED",
                        "sl_order_id": "",
                        "sl_price": sl_p,
                        "liq_price": liq_p,
                        "current_price": mark_p,
                        "live_pnl": live_pnl,
                        "peak_pnl": max(0.0, live_pnl),
                        "crossed_nine": live_pnl > 9.0,
                        "early_lock_active": False,
                        "trail_active": False,
                        "trail_label": f"Dyn SL ${SL_DOLLARS:+.2f}",
                        "opened_at": fmt_pkt_dt(),
                    }
                    changed = True

            if changed:
                self._save_state_locked()

        self.append_log(f"[{source_label}] Synced with Bybit: {len(active_exchange_map)} active position(s) on exchange.")

    def _execute_open_order(self, strategy_name: str, coin: str, side: str, ref_price: float):
        if not self.connected:
            ok, err = self.connect_bybit()
            if not ok:
                raise RuntimeError(f"Bybit not connected: {err}")
        sym = self._ensure_markets_and_leverage(coin)

        # Check directly on Bitget before placing any order
        has_active, reason_txt = self._has_exchange_active_exposure(sym)
        if has_active:
            raise RuntimeError(f"Skipped {coin}: {reason_txt}")

        ticker = self.bybit_exchange.fetch_ticker(sym)
        market_price = float(ticker.get("last") or ticker.get("close") or ref_price)
        amount = self._compute_order_amount(sym, market_price)
        if amount <= 0:
            raise ValueError(f"Invalid order amount for {sym}")
        order_side = "buy" if side == "LONG" else "sell"
        order = self.bybit_exchange.create_order(
            symbol=sym,
            type="market",
            side=order_side,
            amount=amount,
        )
        fill_price = float(order.get("average") or order.get("price") or market_price)
        filled_amt = float(order.get("filled") or amount)
        order_id = str(order.get("id") or "")

        # Immediately place initial Stop Loss (-$10.00 equivalent price) on Bitget
        initial_sl_price = target_pnl_to_price(fill_price, side, SL_DOLLARS)
        sl_order_id = self._place_or_update_exchange_sl(sym, side, filled_amt, initial_sl_price)

        self.append_log(
            f"[{coin}] Bybit OPEN {side} | Qty: {filled_amt} @ {fill_price:.4f} | Initial SL: {initial_sl_price:.4f} (-$10) | ID: {order_id}",
            strategy_name,
        )
        return fill_price, filled_amt, sym, order_id, initial_sl_price, sl_order_id

    def _execute_close_order(self, strategy_name: str, coin: str, pos: dict, ref_price: float):
        if not self.connected:
            ok, err = self.connect_bybit()
            if not ok:
                raise RuntimeError(f"Bybit not connected for close: {err}")
        sym = pos.get("symbol") or self._ensure_markets_and_leverage(coin)
        self._cancel_symbol_trigger_orders(sym)
        qty = float(pos.get("amount") or 0.0)
        if qty <= 0:
            qty = self._compute_order_amount(sym, ref_price)
        close_side = "sell" if pos["side"] == "LONG" else "buy"
        order = self.bybit_exchange.create_order(
            symbol=sym,
            type="market",
            side=close_side,
            amount=qty,
            params={"reduceOnly": True},
        )
        exit_price = float(order.get("average") or order.get("price") or ref_price)
        order_id = str(order.get("id") or "")
        self.append_log(f"[{coin}] Bybit CLOSE {pos['side']} | Qty: {qty} @ {exit_price:.4f} | ID: {order_id}", strategy_name)
        return exit_price, order_id

    def _warmup_remaining_locked(self) -> float:
        if not self.running:
            return 0.0
        return max(0.0, self.warmup_until - time.monotonic())

    def _effective_balance_locked(self, st: dict) -> float:
        raw_bal = STRATEGY_MAX_BALANCE + float(st.get("realized_pnl", 0.0))
        return max(0.0, raw_bal)

    def _available_balance_locked(self, st: dict) -> float:
        eff_bal = self._effective_balance_locked(st)
        locked_margin = len(st.get("open_positions", {})) * POSITION_MARGIN
        return max(0.0, eff_bal - locked_margin)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("selected_strategy") in self.strategy_states:
                self.selected_strategy = data["selected_strategy"]
            if "sandbox_mode" in data:
                self.sandbox_mode = bool(data["sandbox_mode"])
            for s, sd in data.get("strategies", {}).items():
                if s in self.strategy_states:
                    st = self.strategy_states[s]
                    st["open_positions"] = sd.get("open_positions", {})
                    closed = sd.get("closed_trades", [])[-200:]
                    for t in closed:
                        if "close_bucket" not in t:
                            t["close_bucket"] = classify_close_bucket(float(t.get("pnl", 0.0)), str(t.get("reason", "")))
                    st["closed_trades"] = closed
                    st["realized_pnl"] = float(sd.get("realized_pnl", 0.0))
                    st["liquidated_count"] = int(sd.get("liquidated_count", 0))
        except Exception:
            pass

    def _save_state_locked(self):
        payload = {
            "selected_strategy": self.selected_strategy,
            "sandbox_mode": self.sandbox_mode,
            "strategies": {
                s: {
                    "open_positions": st["open_positions"],
                    "closed_trades": st["closed_trades"][-200:],
                    "realized_pnl": st["realized_pnl"],
                    "liquidated_count": st["liquidated_count"],
                }
                for s, st in self.strategy_states.items()
            },
        }
        tmp = f"{self.state_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.state_path)

    def append_log(self, msg: str, strategy: str = None):
        strat = strategy or self.selected_strategy
        try:
            self.log_manager.write_event(strat, msg)
        except Exception:
            pass
        line = f"[{fmt_pkt_time()} PKT] {msg}"
        with self.lock:
            st = self.strategy_states.get(strat)
            if st is not None:
                st["log_lines"].append(line)
                st["log_lines"] = st["log_lines"][-300:]

    def _today_realized_pnl_locked(self, st: dict) -> float:
        today_str = fmt_pkt_date()
        return sum(float(t.get("pnl", 0.0)) for t in st["closed_trades"] if str(t.get("time", "")).startswith(today_str))

    def start(self):
        ok, status_msg = self.connect_bybit()
        with self.lock:
            if self.running:
                return {"ok": True, "running": True, "connected": self.connected, "connection_status": self.connection_status}
            self.running = True
            self.warmup_until = time.monotonic() + WARMUP_SECONDS
            self.last_sync_mono = 0.0
            self.stop_event.clear()
        for s in self.strategy_names:
            self.append_log(f"Bot started ({status_msg}). Syncing orders & scanning market for {WARMUP_SECONDS // 60}m warmup.", s)
        if ok:
            threading.Thread(target=self.sync_bybit_positions_and_orders, args=("Initial Warmup Sync",), daemon=True).start()
        self.worker_thread = threading.Thread(target=self._bot_loop, daemon=True)
        self.worker_thread.start()
        return {"ok": True, "running": True, "connected": ok, "connection_status": status_msg}

    def stop(self):
        with self.lock:
            if not self.running:
                return {"ok": True, "running": False, "connected": self.connected, "connection_status": self.connection_status}
            self.stop_event.set()
            self.running = False
            self.warmup_until = 0.0
            self._save_state_locked()
        for s in self.strategy_names:
            self.append_log("Bot stopped.", s)
        return {"ok": True, "running": False, "connected": self.connected, "connection_status": self.connection_status}

    def reset_all_funds(self):
        with self.lock:
            for s in self.strategy_names:
                st = self.strategy_states[s]
                st["open_positions"] = {}
                st["closed_trades"] = []
                st["realized_pnl"] = 0.0
                st["unrealized_pnl"] = 0.0
                st["liquidated_count"] = 0
                for c in st["coins"]:
                    st["scanner_rows"][c]["prev_dir"] = None
                    if st["scanner_rows"][c]["status"] in ("IN TRADE", "DAILY CAP", "COIN LOCKED"):
                        st["scanner_rows"][c]["status"] = "SCANNING" if self.running else "IDLE"
            self._save_state_locked()
        for s in self.strategy_names:
            self.append_log("Dashboard ledger reset to $3,000.00 per strategy.", s)
        return {"ok": True, "reset": "all_strategies"}

    def set_strategy(self, s: str):
        with self.lock:
            if s not in self.strategy_states:
                return {"ok": False}
            self.selected_strategy = s
            self._save_state_locked()
        return {"ok": True, "strategy": s}

    def close_trade(self, coin: str, strat: str = None):
        s = strat or self.selected_strategy
        with self.lock:
            st = self.strategy_states.get(s)
            if not st or coin not in st["open_positions"]:
                return {"ok": False}
            pos = dict(st["open_positions"][coin])
        try:
            exit_p, order_id = self._execute_close_order(s, coin, pos, float(pos["current_price"]))
        except Exception as e:
            self.append_log(f"[{coin}] Manual close failed: {str(e)[:120]}", s)
            return {"ok": False, "error": str(e)}
        with self.lock:
            st = self.strategy_states.get(s)
            if st and coin in st["open_positions"]:
                active_pos = st["open_positions"].pop(coin)
                pnl = self._pnl(active_pos, exit_p)
                self._close_locked(st, coin, active_pos, exit_p, pnl, "Manual Close", order_id=order_id)
                self._save_state_locked()
        return {"ok": True}

    def _pnl(self, pos: dict, price: float) -> float:
        e = float(pos["entry"])
        return NOTIONAL * (((price - e) / e) if pos["side"] == "LONG" else ((e - price) / e))

    def _close_locked(self, st: dict, coin: str, pos: dict, exit_p: float, pnl: float, reason: str, order_id: str = ""):
        if reason.startswith("LIQUIDATED"):
            st["liquidated_count"] += 1
            pnl = max(pnl, -POSITION_MARGIN)
        bucket = classify_close_bucket(pnl, reason)
        if bucket == "BE" and abs(pnl) < 1e-9:
            pnl = BE_PROFIT_LOCK
        st["realized_pnl"] += float(pnl)
        liq_p = float(pos.get("liq_price", estimate_liq_price(float(pos["entry"]), pos["side"])))
        sl_p = float(pos.get("sl_price", target_pnl_to_price(float(pos["entry"]), pos["side"], SL_DOLLARS)))
        ts_pkt = fmt_pkt_dt()
        st["closed_trades"].append({
            "time": ts_pkt,
            "coin": coin,
            "side": pos["side"],
            "entry": float(pos["entry"]),
            "sl_price": sl_p,
            "liq_price": liq_p,
            "exit": float(exit_p),
            "peak_pnl": float(pos.get("peak_pnl", pnl)),
            "pnl": float(pnl),
            "reason": reason,
            "close_bucket": bucket,
            "order_id": order_id,
        })
        self.log_manager.record_trade(
            st["name"],
            "SANDBOX" if self.sandbox_mode else "LIVE",
            coin,
            pos["side"],
            float(pos["entry"]),
            sl_p,
            liq_p,
            float(exit_p),
            float(pos.get("peak_pnl", pnl)),
            bool(pos.get("trail_active", False) or pos.get("early_lock_active", False)),
            float(pnl),
            reason,
            bucket,
            order_id=order_id,
        )

    def _eval_coin(self, strat: str, coin: str, df_raw: pd.DataFrame):
        if strat == "Supertrend + ADX":
            calc = compute_supertrend_adx(df_raw)
            closed = calc.iloc[-2] if len(calc) >= 2 else calc.iloc[-1]
            p = float(calc.iloc[-1]["close"])
            d, adx = int(closed["st_dir"]), float(closed["adx"])
            ok = adx >= 22.0
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if prev is not None and d != prev and ok:
                    sig = "LONG" if d == 1 else "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = d
            return p, sig, {"price": f"{p:.4f}", "indicator": f"ST {float(closed['supertrend']):.4f} ({'UP' if d == 1 else 'DN'})", "filter": f"ADX {adx:.1f} ({'PASS' if ok else 'LOW'})"}

        if strat == "VWAP + Volume":
            calc = compute_vwap_volume(df_raw)
            closed = calc.iloc[-2] if len(calc) >= 2 else calc.iloc[-1]
            p = float(calc.iloc[-1]["close"])
            vr, ok, sd = float(closed["vol_ratio"]), bool(closed["vol_ok"]), int(closed["signal_dir"])
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if sd == 1 and prev != 1:
                    sig = "LONG"
                elif sd == -1 and prev != -1:
                    sig = "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
            return p, sig, {"price": f"{p:.4f}", "indicator": f"VWAP {float(closed['vwap']):.4f}", "filter": f"Vol {vr:.2f}x ({'PASS' if ok else 'LOW'})"}

        if strat == "11 Fibonacci Pullback":
            calc = compute_fibonacci_pullback(df_raw)
            closed = calc.iloc[-2] if len(calc) >= 2 else calc.iloc[-1]
            p = float(calc.iloc[-1]["close"])
            f618, ema, td, sd = float(closed["fib_618"]), float(closed["ema"]), int(closed["trend_dir"]), int(closed["signal_dir"])
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if sd == 1 and prev != 1:
                    sig = "LONG"
                elif sd == -1 and prev != -1:
                    sig = "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
            return p, sig, {"price": f"{p:.4f}", "indicator": f"Fib0.618 {f618:.4f}", "filter": f"EMA50 {ema:.4f} ({'UP' if td == 1 else 'DN'})"}

        if strat == "EMA 9/15 Crossover (Multi-Coin)":
            calc = compute_ema_9_15(df_raw)
            closed = calc.iloc[-2] if len(calc) >= 2 else calc.iloc[-1]
            p = float(calc.iloc[-1]["close"])
            e9, e15 = float(closed["ema_9"]), float(closed["ema_15"])
            sd = int(closed["signal_dir"])
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if sd == 1 and prev != 1:
                    sig = "LONG"
                elif sd == -1 and prev != -1:
                    sig = "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
            return p, sig, {
                "price": f"{p:.4f}",
                "indicator": f"EMA9 {e9:.4f} / EMA15 {e15:.4f}",
                "filter": f"Trend {'BULL' if e9 > e15 else 'BEAR'} ({'CROSS' if sd != 0 else 'WAIT'})",
            }

        variant_map = {
            "S/R Rejection + 15m L/S Plan": "app15m",
            "S/R Rejection + 15m Auto": "app36",
            "S/R Rejection + EMA 20/50": "main3",
        }
        variant = variant_map.get(strat, "app15m")
        res = compute_sr_rejection_plan(df_raw, strategy_variant=variant)
        p = res["price"]
        raw_sig = res["signal"]
        sig = "NONE"
        with self.lock:
            prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
            if raw_sig in ("LONG", "SHORT") and prev != raw_sig:
                sig = raw_sig
            self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = raw_sig
        return p, sig, {
            "price": f"{p:.4f}",
            "indicator": f"{res['zone']} | {res['status_txt']}",
            "filter": f"{res['bias']} (E20 {res['ema20']:.2f})",
        }

    def _get_public_exchange(self):
        if not hasattr(self, "_pub_exchange") or self._pub_exchange is None:
            self._pub_exchange = ccxt.bybit({
                "enableRateLimit": True,
                "timeout": 15000,
                "options": {
                    "defaultType": "swap",
                    "defaultSubType": "linear",
                    "fetchMarkets": ["linear"],
                },
            })
            self._pub_exchange.load_markets()
        return self._pub_exchange

    def _fetch_coin_df(self, coin: str):
        pub = self._get_public_exchange()
        pub_sym = resolve_symbol(pub, coin)
        ohlcv = pub.fetch_ohlcv(pub_sym, timeframe=TIMEFRAME, limit=150)
        if not ohlcv or len(ohlcv) < 30:
            raise RuntimeError(f"Insufficient OHLCV on Bybit for {coin}")
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(PKT_TZ)
        return df

    def _bot_loop(self):
        while not self.stop_event.is_set():
            try:
                with self.lock:
                    warmup_rem_now = self._warmup_remaining_locked()
                if warmup_rem_now > 0.0 and (time.monotonic() - self.last_sync_mono) >= WARMUP_SYNC_INTERVAL_SECONDS:
                    self.last_sync_mono = time.monotonic()
                    self.sync_bybit_positions_and_orders("Warmup Sync")

                coins = sorted({c for cs in STRATEGY_COINS.values() for c in cs})
                dfs = {}
                for c in coins:
                    if self.stop_event.is_set():
                        break
                    try:
                        dfs[c] = self._fetch_coin_df(c)
                    except Exception as e:
                        self.append_log(f"[{c}] Bybit fetch error: {str(e)[:120]}")

                changed = False
                for s, cs in STRATEGY_COINS.items():
                    upnl = 0.0
                    for c in cs:
                        if c not in dfs:
                            continue
                        p, sig, info = self._eval_coin(s, c, dfs[c])

                        pos_to_close = None
                        close_reason = None
                        sl_update_payload = None
                        should_open = False

                        with self.lock:
                            st = self.strategy_states[s]
                            warmup_rem = self._warmup_remaining_locked()
                            in_warmup = warmup_rem > 0.0
                            daily_pnl = self._today_realized_pnl_locked(st)
                            daily_cap_hit = daily_pnl <= DAILY_MAX_LOSS

                            if c in st["open_positions"]:
                                pos = st["open_positions"][c]
                                liq_p = float(pos["liq_price"])
                                pnl = self._pnl(pos, p)
                                pos["current_price"], pos["live_pnl"] = p, pnl
                                pos["peak_pnl"] = max(float(pos.get("peak_pnl", 0.0)), pnl)
                                peak_val = float(pos["peak_pnl"])
                                if peak_val > 9.0:
                                    pos["crossed_nine"] = True
                                crossed_9 = bool(pos.get("crossed_nine", False)) or (peak_val > 9.0)

                                active_trigger, active_label, rule_hit, rule_reason, mode_tag = evaluate_exit_rules(
                                    peak_pnl=peak_val,
                                    current_pnl=pnl,
                                    crossed_nine=crossed_9,
                                )
                                prev_trigger = float(pos.get("trail_stop_pnl", SL_DOLLARS))
                                pos["trail_active"] = mode_tag in ("TRAIL", "EARLY_LOCK", "PROFIT_LOCK")
                                pos["early_lock_active"] = mode_tag == "EARLY_LOCK"
                                pos["trail_stop_pnl"] = active_trigger
                                pos["trail_label"] = active_label

                                new_sl_price = target_pnl_to_price(float(pos["entry"]), pos["side"], active_trigger)
                                pos["sl_price"] = new_sl_price

                                if is_price_liquidated(pos["side"], p, liq_p, pnl):
                                    pos_to_close = dict(pos)
                                    close_reason = f"LIQUIDATED (@ {liq_p:.4f})"
                                elif rule_hit and rule_reason:
                                    pos_to_close = dict(pos)
                                    close_reason = rule_reason
                                else:
                                    upnl += pnl
                                    if active_trigger > prev_trigger + 0.05 and pos.get("symbol"):
                                        sl_update_payload = {
                                            "sym": pos["symbol"],
                                            "side": pos["side"],
                                            "qty": float(pos.get("amount") or 0.0),
                                            "new_sl_price": new_sl_price,
                                            "old_sl_id": str(pos.get("sl_order_id") or ""),
                                            "trigger_pnl": active_trigger,
                                        }
                            else:
                                st["unrealized_pnl"] = upnl
                                avail_bal = self._available_balance_locked(st)
                                global_locked, _ = self._global_coin_in_trade_locked(c)
                                if (
                                    (not in_warmup)
                                    and (not global_locked)
                                    and sig in ("LONG", "SHORT")
                                    and len(st["open_positions"]) < MAX_OPEN_TRADES
                                    and not daily_cap_hit
                                    and avail_bal >= POSITION_MARGIN
                                ):
                                    should_open = True

                        if sl_update_payload is not None and sl_update_payload["qty"] > 0:
                            new_sl_id = self._place_or_update_exchange_sl(
                                sl_update_payload["sym"],
                                sl_update_payload["side"],
                                sl_update_payload["qty"],
                                sl_update_payload["new_sl_price"],
                                sl_update_payload["old_sl_id"],
                            )
                            if new_sl_id:
                                with self.lock:
                                    if c in self.strategy_states[s]["open_positions"]:
                                        self.strategy_states[s]["open_positions"][c]["sl_order_id"] = new_sl_id
                                        changed = True

                        if pos_to_close is not None:
                            try:
                                exit_p, order_id = self._execute_close_order(s, c, pos_to_close, p)
                                with self.lock:
                                    st = self.strategy_states[s]
                                    if c in st["open_positions"]:
                                        active_pos = st["open_positions"].pop(c)
                                        final_pnl = self._pnl(active_pos, exit_p)
                                        self._close_locked(st, c, active_pos, exit_p, final_pnl, close_reason, order_id=order_id)
                                        changed = True
                            except Exception as e:
                                self.append_log(f"[{c}] Bybit close failed: {str(e)[:120]}", s)
                                with self.lock:
                                    st = self.strategy_states[s]
                                    if c in st["open_positions"]:
                                        upnl += float(st["open_positions"][c].get("live_pnl", 0.0))

                        elif should_open:
                            try:
                                fill_p, fill_qty, sym_used, order_id, init_sl_p, sl_oid = self._execute_open_order(s, c, sig, p)
                                liq_p = estimate_liq_price(fill_p, sig, LEVERAGE)
                                with self.lock:
                                    st = self.strategy_states[s]
                                    global_locked_now, _ = self._global_coin_in_trade_locked(c)
                                    if (not global_locked_now) and c not in st["open_positions"] and len(st["open_positions"]) < MAX_OPEN_TRADES:
                                        st["open_positions"][c] = {
                                            "strategy": safe_slug(s)[:8].upper(),
                                            "side": sig,
                                            "entry": fill_p,
                                            "amount": fill_qty,
                                            "symbol": sym_used,
                                            "order_id": order_id,
                                            "sl_order_id": sl_oid,
                                            "sl_price": init_sl_p,
                                            "liq_price": liq_p,
                                            "current_price": fill_p,
                                            "live_pnl": 0.0,
                                            "peak_pnl": 0.0,
                                            "crossed_nine": False,
                                            "early_lock_active": False,
                                            "trail_active": False,
                                            "trail_stop_pnl": SL_DOLLARS,
                                            "trail_label": f"Dyn SL ${SL_DOLLARS:+.2f}",
                                            "opened_at": fmt_pkt_dt(),
                                        }
                                        changed = True
                            except Exception as e:
                                self.append_log(f"[{c}] Bybit open skipped/failed: {str(e)[:120]}", s)

                        with self.lock:
                            st = self.strategy_states[s]
                            warmup_rem = self._warmup_remaining_locked()
                            in_warmup = warmup_rem > 0.0
                            daily_cap_hit = self._today_realized_pnl_locked(st) <= DAILY_MAX_LOSS
                            global_locked, locked_strat = self._global_coin_in_trade_locked(c)
                            if c in st["open_positions"]:
                                row_status = "IN TRADE"
                            elif global_locked:
                                row_status = f"ACTIVE ({safe_slug(locked_strat)[:8].upper()})"
                            elif in_warmup:
                                row_status = f"WARMUP ({int(np.ceil(warmup_rem))}s)"
                            elif daily_cap_hit:
                                row_status = "DAILY CAP"
                            else:
                                row_status = "SCANNING"
                            st["scanner_rows"][c].update({
                                "price": info["price"],
                                "indicator": info["indicator"],
                                "filter": info["filter"],
                                "signal": sig,
                                "status": row_status,
                                "updated": f"{fmt_pkt_time()} PKT",
                            })
                            st["unrealized_pnl"] = upnl

                if changed:
                    with self.lock:
                        self._save_state_locked()
            except Exception as e:
                self.append_log(f"Loop error: {str(e)[:140]}")

            steps = max(1, int(round(POLL_INTERVAL_SECONDS / 0.1)))
            for _ in range(steps):
                if self.stop_event.is_set():
                    break
                time.sleep(0.1)

    def payload(self) -> dict:
        with self.lock:
            s = self.selected_strategy
            st = self.strategy_states[s]
            avail_bal = self._available_balance_locked(st)
            eff_bal = self._effective_balance_locked(st)
            warmup_rem = int(np.ceil(self._warmup_remaining_locked()))
            positions_out = []
            for c, p in st["open_positions"].items():
                peak_val = float(p.get("peak_pnl", 0.0))
                curr_val = float(p.get("live_pnl", 0.0))
                crossed_9 = bool(p.get("crossed_nine", False)) or (peak_val > 9.0)
                _, active_label, _, _, _ = evaluate_exit_rules(peak_val, curr_val, crossed_9=crossed_9)
                sl_val = float(p.get("sl_price", target_pnl_to_price(float(p["entry"]), p["side"], SL_DOLLARS)))
                positions_out.append({
                    "coin": c,
                    "strategy": p["strategy"],
                    "side": p["side"],
                    "entry": f"{p['entry']:.4f}",
                    "sl_price": f"{sl_val:.4f}",
                    "liq_price": f"{p['liq_price']:.4f}",
                    "current": f"{p['current_price']:.4f}",
                    "live_pnl": f"${p['live_pnl']:+.2f}",
                    "live_pnl_num": p["live_pnl"],
                    "peak_pnl": f"${p['peak_pnl']:+.2f}",
                    "trail_lock": active_label,
                    "opened_at": p.get("opened_at", "-"),
                })
            return {
                "running": self.running,
                "sandbox_mode": self.sandbox_mode,
                "connected": self.connected,
                "connection_status": self.connection_status,
                "warmup_remaining_sec": warmup_rem,
                "strategies": self.strategy_names,
                "selected_strategy": s,
                "max_open_trades": MAX_OPEN_TRADES,
                "open_count": len(st["open_positions"]),
                "max_balance": STRATEGY_MAX_BALANCE,
                "strategy_balance": eff_bal,
                "available_balance": avail_bal,
                "liquidations": st["liquidated_count"],
                "unrealized_pnl": st["unrealized_pnl"],
                "realized_pnl": st["realized_pnl"],
                "scanner": [{"coin": c, **st["scanner_rows"][c]} for c in st["coins"]],
                "positions": positions_out,
                "history": [
                    {
                        "time": t["time"],
                        "coin": t["coin"],
                        "side": t["side"],
                        "entry": f"{t['entry']:.4f}",
                        "liq_price": f"{t['liq_price']:.4f}",
                        "exit": f"{t['exit']:.4f}",
                        "pnl": f"${t['pnl']:+.2f}",
                        "pnl_num": t["pnl"],
                        "reason": t["reason"],
                    }
                    for t in reversed(st["closed_trades"])
                ],
                "logs": list(st["log_lines"]),
                "server_time": fmt_pkt_dt(),
            }

    def all_strategies_report(self) -> dict:
        with self.lock:
            summary_rows = []
            trade_rows = []
            total_realized = 0.0
            total_unrealized = 0.0
            total_available = 0.0
            total_open_count = 0
            total_open_upnl = 0.0
            total_closed = 0
            total_wins = 0
            total_win_profit = 0.0
            total_losses = 0
            total_loss_amount = 0.0
            total_be = 0
            total_be_pnl = 0.0
            total_liq = 0

            for s in self.strategy_names:
                st = self.strategy_states[s]
                closed = st["closed_trades"]
                opens = st["open_positions"]

                win_trades = [t for t in closed if classify_close_bucket(float(t.get("pnl", 0.0)), str(t.get("reason", ""))) == "WIN"]
                loss_trades = [t for t in closed if classify_close_bucket(float(t.get("pnl", 0.0)), str(t.get("reason", ""))) == "LOSS"]
                be_trades = [t for t in closed if classify_close_bucket(float(t.get("pnl", 0.0)), str(t.get("reason", ""))) == "BE"]

                wins = len(win_trades)
                losses = len(loss_trades)
                be_cnt = len(be_trades)
                win_profit = sum(float(t.get("pnl", 0.0)) for t in win_trades)
                loss_amount = sum(float(t.get("pnl", 0.0)) for t in loss_trades)
                be_pnl = sum(float(t.get("pnl", 0.0)) for t in be_trades)

                closed_cnt = len(closed)
                open_cnt = len(opens)
                open_upnl = sum(float(p.get("live_pnl", 0.0)) for p in opens.values())
                rpnl = float(st["realized_pnl"])
                upnl = float(st["unrealized_pnl"])
                avail = self._available_balance_locked(st)
                liq = int(st["liquidated_count"])
                win_rate = (wins / closed_cnt * 100.0) if closed_cnt > 0 else 0.0

                total_realized += rpnl
                total_unrealized += upnl
                total_available += avail
                total_open_count += open_cnt
                total_open_upnl += open_upnl
                total_closed += closed_cnt
                total_wins += wins
                total_win_profit += win_profit
                total_losses += losses
                total_loss_amount += loss_amount
                total_be += be_cnt
                total_be_pnl += be_pnl
                total_liq += liq

                summary_rows.append({
                    "strategy": s, "open_count": open_cnt, "open_upnl": open_upnl,
                    "net_realized_pnl": rpnl, "be_pnl": be_pnl, "be_count": be_cnt,
                    "loss_amount": loss_amount, "losses": losses, "win_profit": win_profit,
                    "wins": wins, "closed_count": closed_cnt, "available_balance": avail,
                    "win_rate": f"{win_rate:.1f}%", "liquidations": liq,
                    "unrealized_pnl": upnl, "realized_pnl": rpnl, "net_pnl": rpnl + upnl,
                })

                for c, p in opens.items():
                    trade_rows.append({
                        "time": p.get("opened_at") or fmt_pkt_dt(),
                        "status": "OPEN", "strategy": s, "coin": c, "side": p["side"],
                        "entry": f"{float(p['entry']):.4f}", "exit_or_curr": f"{float(p['current_price']):.4f}",
                        "peak_pnl": float(p.get("peak_pnl", 0.0)), "pnl": float(p["live_pnl"]), "reason": "Running",
                    })

                for t in closed:
                    trade_rows.append({
                        "time": t.get("time", "-"), "status": "CLOSED", "strategy": s,
                        "coin": t["coin"], "side": t["side"],
                        "entry": f"{float(t['entry']):.4f}", "exit_or_curr": f"{float(t['exit']):.4f}",
                        "peak_pnl": float(t.get("peak_pnl", t.get("pnl", 0.0))), "pnl": float(t["pnl"]),
                        "reason": t.get("reason", "-"),
                    })

            trade_rows.sort(key=lambda r: r["time"], reverse=True)
            overall_wr = (total_wins / total_closed * 100.0) if total_closed > 0 else 0.0
            return {
                "generated_at": fmt_pkt_dt(),
                "totals": {
                    "available_balance": total_available, "open_count": total_open_count,
                    "open_upnl": total_open_upnl, "net_realized_pnl": total_realized,
                    "be_pnl": total_be_pnl, "be_count": total_be,
                    "loss_amount": total_loss_amount, "losses": total_losses,
                    "win_profit": total_win_profit, "wins": total_wins,
                    "closed_count": total_closed, "win_rate": f"{overall_wr:.1f}%",
                    "liquidations": total_liq, "unrealized_pnl": total_unrealized,
                    "realized_pnl": total_realized, "net_pnl": total_realized + total_unrealized,
                },
                "strategies": summary_rows,
                "trades": trade_rows,
            }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
bot_engine = FuturesBotEngine(os.path.join(BASE_DIR, "runtime_data_bybit"))
app = Flask(__name__)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#0f172a" />
  <link rel="icon" type="image/svg+xml" href="/logo.svg" />
  <title>15m Futures Bot - Bybit PKT ($3,000 Cap | $500 @ 15x)</title>
  <style>
    body { margin: 0; font-family: Arial, sans-serif; background: #0f172a; color: #e2e8f0; }
    .bar { background: #111827; padding: 12px 16px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; border-bottom: 1px solid #1e293b; }
    .brand { display: flex; align-items: center; gap: 10px; color: #38bdf8; font-weight: 700; }
    .brand img { width: 32px; height: 32px; border-radius: 8px; display: block; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; padding: 12px 16px; }
    .kpi { background: #1e293b; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; }
    .wrap { padding: 0 16px 20px; display: flex; flex-direction: column; gap: 14px; }
    .tbox { overflow-x: auto; direction: ltr; text-align: left; background: #111827; border-radius: 8px; border: 1px solid #1e293b; }
    table { width: 100%; direction: ltr; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px; text-align: center; border-bottom: 1px solid #1e293b; white-space: nowrap; }
    th { background: #1e293b; }
    button, select { padding: 6px 10px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #fff; cursor: pointer; }
    .btn-reset { background: #7f1d1d; border-color: #ef4444; font-weight: 700; }
    .btn-report { background: #0284c7; border-color: #38bdf8; font-weight: 700; }
    .pos { color: #22c55e; font-weight: 700; }
    .neg { color: #ef4444; font-weight: 700; }
    .warn { color: #f59e0b; font-weight: 700; }
    .avail { color: #38bdf8; font-weight: 700; }
    .pkt-pill { background: #1e293b; border: 1px solid #334155; padding: 5px 9px; border-radius: 6px; font-size: 12px; color: #94a3b8; }
    .logs { background: #020617; padding: 10px; height: 220px; overflow-y: auto; border-radius: 8px; font-family: monospace; font-size: 12px; white-space: pre-wrap; border: 1px solid #1e293b; }
    .modal { display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.85); z-index: 1000; overflow-y: auto; padding: 20px; }
    .modal-box { max-width: 1280px; margin: 0 auto; background: #111827; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .modal-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; border-bottom: 1px solid #1e293b; padding-bottom: 10px; margin-bottom: 12px; flex-wrap: wrap; }
    .sec-title { font-size: 14px; font-weight: 700; color: #38bdf8; margin: 14px 0 8px; }
    .ltr-box { direction: ltr; text-align: left; }
    .ltr-box table { direction: ltr; }
    .ltr-box th, .ltr-box td { text-align: center; }
    .ltr-box td.strat-col { text-align: left; font-weight: 700; }
    .total-row td { background: #1e293b; font-weight: 700; border-top: 2px solid #475569; }
  </style>
</head>
<body>
  <div class="bar">
    <div class="brand"><img src="/logo.svg" alt="Logo" /><span id="title">15m Futures Bot - Bybit ($3,000 Cap | $500 @ 15x)</span></div>
    <div class="controls">
      <select id="strat" onchange="post('/api/strategy',{strategy:this.value})"></select>
      <label style="color:#f59e0b;font-weight:700;cursor:pointer;">
        <input type="checkbox" id="sandboxChk" onchange="toggleSandbox(this.checked)" /> Sandbox (Demo)
      </label>
      <span id="connBadge" class="warn">DISCONNECTED</span>
      <span id="pktClock" class="pkt-pill">PKT: -</span>
      <button id="btnStart" type="button" onclick="post('/api/start')">Start</button>
      <button id="btnStop" type="button" onclick="post('/api/stop')">Stop</button>
      <button id="btnReset" class="btn-reset" type="button" onclick="resetFunds()">Reset Funds</button>
      <button id="btnReport" class="btn-report" type="button" onclick="openReport()">Report</button>
    </div>
  </div>
  <div class="kpis">
    <div class="kpi"><div>Status</div><div id="st">-</div></div>
    <div class="kpi"><div>Available Balance</div><div id="av" class="avail">$3,000.00</div></div>
    <div class="kpi"><div>Open</div><div id="op">0 / 5</div></div>
    <div class="kpi"><div>Liquidations</div><div id="lq">0</div></div>
    <div class="kpi"><div>Unrealized PnL</div><div id="up">$+0.00</div></div>
    <div class="kpi"><div>Realized PnL</div><div id="rp">$+0.00</div></div>
  </div>
  <div class="wrap">
    <div class="tbox"><table><thead><tr><th>Coin</th><th>Price</th><th>Indicator</th><th>Filter</th><th>Signal</th><th>Status</th><th>Updated (PKT)</th></tr></thead><tbody id="sc"></tbody></table></div>
    <div class="tbox"><table><thead><tr><th>Coin</th><th>Side</th><th>Entry</th><th>Active SL</th><th>Liq</th><th>Current</th><th>Live PnL</th><th>Peak</th><th>Trail / Lock</th><th>Opened (PKT)</th><th>Action</th></tr></thead><tbody id="ps"></tbody></table></div>
    <div class="logs" id="lg">Connecting to server...</div>
  </div>

  <div id="reportModal" class="modal">
    <div class="modal-box">
      <div class="modal-head">
        <div>
          <strong style="font-size:16px;color:#38bdf8;">All Strategies Performance Report (PKT)</strong>
          <div id="repTime" style="font-size:12px;color:#94a3b8;margin-top:3px;">Generated: -</div>
        </div>
        <div>
          <button type="button" onclick="openReport()">Refresh</button>
          <button type="button" onclick="closeReport()">Close</button>
        </div>
      </div>
      <div class="kpis" id="repKpis" style="padding:0 0 10px 0;"></div>
      <div class="sec-title">Strategy-Wise Summary Chart</div>
      <div class="tbox ltr-box">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Closed Trades</th>
              <th>Win Trades</th>
              <th>Total Profit ($)</th>
              <th>SL / Loss Trades</th>
              <th>Total Loss ($)</th>
              <th>BE Trades</th>
              <th>BE Fees / Slippage ($)</th>
              <th>Net Realized PnL ($)</th>
              <th>Open Trades ($ Unrealized)</th>
            </tr>
          </thead>
          <tbody id="repStratBody"></tbody>
        </table>
      </div>
      <div class="sec-title">Individual Trades / Candle Log (Pakistan Standard Time)</div>
      <div class="tbox">
        <table>
          <thead>
            <tr>
              <th>Time (PKT)</th><th>Status</th><th>Strategy</th><th>Coin</th><th>Side</th><th>Entry</th><th>Current / Exit</th><th>Peak PnL</th><th>PnL</th><th>Reason</th>
            </tr>
          </thead>
          <tbody id="repTradesBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const fmt = n => (n >= 0 ? '+$' : '-$') + Math.abs(n).toFixed(2);
    const fmtUsd = n => '$' + Number(n || 0).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
    const pnlCls = n => (n > 0 ? 'pos' : (n < 0 ? 'neg' : ''));
    const fmtTimer = sec => {
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      return `${m}:${String(s).padStart(2, '0')}`;
    };
    async function post(u, b={}) {
      try {
        const r = await fetch(u, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(b)});
        const data = await r.json().catch(() => ({}));
        if (!r.ok || data.ok === false) {
          if (data.error) alert(data.error);
        }
        await tick();
      } catch (e) {
        document.getElementById('lg').textContent = 'Action error: ' + e;
      }
    }
    async function toggleSandbox(val) {
      await post('/api/sandbox', {sandbox_mode: val});
    }
    async function resetFunds() {
      if (!confirm('Reset dashboard ledger, open positions, and PnL across ALL strategies to $3,000.00?')) return;
      await post('/api/reset-funds');
      if (document.getElementById('reportModal').style.display === 'block') {
        await openReport();
      }
    }
    async function openReport() {
      const modal = document.getElementById('reportModal');
      modal.style.display = 'block';
      document.getElementById('repTime').textContent = 'Loading report...';
      try {
        const res = await fetch('/api/report');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const r = await res.json();
        document.getElementById('repTime').textContent = 'Report Time: ' + r.generated_at;
        const t = r.totals;
        document.getElementById('repKpis').innerHTML = `
          <div class="kpi"><div>Total Available</div><div class="avail">${fmtUsd(t.available_balance)}</div></div>
          <div class="kpi"><div>Total Open</div><div>${t.open_count} (${fmt(t.open_upnl)})</div></div>
          <div class="kpi"><div>Total Closed</div><div>${t.closed_count} (W:${t.wins} / L:${t.losses} / BE:${t.be_count})</div></div>
          <div class="kpi"><div>Win Rate</div><div>${t.win_rate}</div></div>
          <div class="kpi"><div>Unrealized PnL</div><div class="${pnlCls(t.unrealized_pnl)}">${fmt(t.unrealized_pnl)}</div></div>
          <div class="kpi"><div>Realized PnL</div><div class="${pnlCls(t.realized_pnl)}">${fmt(t.realized_pnl)}</div></div>
          <div class="kpi"><div>Net Total PnL</div><div class="${pnlCls(t.net_pnl)}">${fmt(t.net_pnl)}</div></div>
        `;
        const stratRowsHtml = r.strategies.map(s => `
          <tr>
            <td class="strat-col">${s.strategy}</td>
            <td>${s.closed_count}</td>
            <td>${s.wins}</td>
            <td class="${pnlCls(s.win_profit)}">${fmt(s.win_profit)}</td>
            <td>${s.losses}</td>
            <td class="${pnlCls(s.loss_amount)}">${fmt(s.loss_amount)}</td>
            <td>${s.be_count}</td>
            <td class="${pnlCls(s.be_pnl)}">${fmt(s.be_pnl)}</td>
            <td class="${pnlCls(s.net_realized_pnl)}">${fmt(s.net_realized_pnl)}</td>
            <td>${s.open_count} (${fmt(s.open_upnl)})</td>
          </tr>
        `).join('');
        const totalRowHtml = `
          <tr class="total-row">
            <td class="strat-col">Total</td>
            <td>${t.closed_count}</td>
            <td>${t.wins}</td>
            <td class="${pnlCls(t.win_profit)}">${fmt(t.win_profit)}</td>
            <td>${t.losses}</td>
            <td class="${pnlCls(t.loss_amount)}">${fmt(t.loss_amount)}</td>
            <td>${t.be_count}</td>
            <td class="${pnlCls(t.be_pnl)}">${fmt(t.be_pnl)}</td>
            <td class="${pnlCls(t.net_realized_pnl)}">${fmt(t.net_realized_pnl)}</td>
            <td>${t.open_count} (${fmt(t.open_upnl)})</td>
          </tr>
        `;
        document.getElementById('repStratBody').innerHTML = stratRowsHtml + totalRowHtml;
        document.querySelectorAll('#reportModal .tbox').forEach(box => { box.scrollLeft = 0; });
        document.getElementById('repTradesBody').innerHTML = r.trades.length ? r.trades.map(tr => `
          <tr>
            <td>${tr.time}</td>
            <td>${tr.status}</td>
            <td style="text-align:left;">${tr.strategy}</td>
            <td>${tr.coin}</td>
            <td>${tr.side}</td>
            <td>${tr.entry}</td>
            <td>${tr.exit_or_curr}</td>
            <td class="${pnlCls(tr.peak_pnl)}">${fmt(tr.peak_pnl)}</td>
            <td class="${pnlCls(tr.pnl)}">${fmt(tr.pnl)}</td>
            <td>${tr.reason}</td>
          </tr>
        `).join('') : `<tr><td colspan="10">No trades recorded yet.</td></tr>`;
      } catch (e) {
        document.getElementById('repTime').textContent = 'Report error: ' + e;
      }
    }
    function closeReport() {
      document.getElementById('reportModal').style.display = 'none';
    }
    async function tick() {
      try {
        const res = await fetch('/api/state');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const d = await res.json();
        const s = document.getElementById('strat');
        if (s.options.length !== d.strategies.length) {
          s.innerHTML = '';
          d.strategies.forEach(x => { const o = document.createElement('option'); o.value = x; o.textContent = x; s.appendChild(o); });
        }
        s.value = d.selected_strategy;
        const sbChk = document.getElementById('sandboxChk');
        if (sbChk) {
          sbChk.checked = Boolean(d.sandbox_mode);
          sbChk.disabled = Boolean(d.running);
        }
        const bEl = document.getElementById('connBadge');
        if (bEl) {
          bEl.textContent = d.connection_status || (d.connected ? 'CONNECTED' : 'DISCONNECTED');
          bEl.className = d.connected ? 'pos' : 'warn';
        }
        const clk = document.getElementById('pktClock');
        if (clk && d.server_time) {
          clk.textContent = d.server_time;
        }
        const stEl = document.getElementById('st');
        if (!d.running) {
          stEl.className = '';
          stEl.textContent = 'STOPPED';
        } else if (d.warmup_remaining_sec > 0) {
          stEl.className = 'warn';
          stEl.textContent = `WARMUP & SYNC (${fmtTimer(d.warmup_remaining_sec)})`;
        } else {
          stEl.className = 'pos';
          stEl.textContent = 'RUNNING';
        }
        document.getElementById('av').textContent = fmtUsd(d.available_balance);
        document.getElementById('op').textContent = `${d.open_count} / ${d.max_open_trades}`;
        document.getElementById('lq').textContent = d.liquidations;
        document.getElementById('up').textContent = fmt(d.unrealized_pnl);
        document.getElementById('rp').textContent = fmt(d.realized_pnl);
        document.getElementById('sc').innerHTML = d.scanner.map(r => `<tr><td>${r.coin}</td><td>${r.price}</td><td>${r.indicator}</td><td>${r.filter}</td><td>${r.signal}</td><td>${r.status}</td><td>${r.updated}</td></tr>`).join('');
        document.getElementById('ps').innerHTML = d.positions.length ? d.positions.map(p => `<tr><td>${p.coin}</td><td>${p.side}</td><td>${p.entry}</td><td>${p.sl_price}</td><td>${p.liq_price}</td><td>${p.current}</td><td class="${pnlCls(p.live_pnl_num)}">${p.live_pnl}</td><td>${p.peak_pnl}</td><td>${p.trail_lock}</td><td>${p.opened_at}</td><td><button type="button" onclick="post('/api/close-trade',{coin:'${p.coin}'})">Close</button></td></tr>`).join('') : `<tr><td colspan="11">No open positions</td></tr>`;
        document.getElementById('lg').textContent = d.logs.length ? d.logs.join('\n') : 'No logs yet.';
      } catch (e) {
        const stEl = document.getElementById('st');
        stEl.className = 'neg';
        stEl.textContent = 'ERROR';
        document.getElementById('lg').textContent = 'Dashboard fetch error: ' + e;
      }
    }
    tick(); setInterval(tick, 1500);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/health")
def health():
    return jsonify({"ok": True, "time_pkt": fmt_pkt_dt()})


@app.route("/logo.svg")
def logo_svg():
    return Response(SVG_LOGO, mimetype="image/svg+xml")


@app.route("/api/state")
def api_state():
    return jsonify(bot_engine.payload())


@app.route("/api/report")
def api_report():
    return jsonify(bot_engine.all_strategies_report())


@app.route("/api/start", methods=["POST"])
def api_start():
    return jsonify(bot_engine.start())


@app.route("/api/stop", methods=["POST"])
def api_stop():
    return jsonify(bot_engine.stop())


@app.route("/api/sandbox", methods=["POST"])
def api_sandbox():
    b = request.get_json(silent=True) or {}
    return jsonify(bot_engine.set_sandbox_mode(b.get("sandbox_mode", True)))


@app.route("/api/reset-funds", methods=["POST"])
def api_reset_funds():
    return jsonify(bot_engine.reset_all_funds())


@app.route("/api/strategy", methods=["POST"])
def api_strategy():
    return jsonify(bot_engine.set_strategy((request.get_json(silent=True) or {}).get("strategy", "")))


@app.route("/api/close-trade", methods=["POST"])
def api_close_trade():
    b = request.get_json(silent=True) or {}
    return jsonify(bot_engine.close_trade(b.get("coin", ""), b.get("strategy")))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)
