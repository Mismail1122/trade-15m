"""
BTC AI Level Detector v4.38 Web + Paper Trading Demo
Mobile-responsive web app built with FastAPI + Lightweight Charts.
Deployable on GitHub + Railway.
"""
import asyncio
import json
import os
import threading
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

API = "https://fapi.binance.com"
DEFAULT_SYMBOL = "BTCUSDT"
ALLOWED_SYMBOLS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "XAUUSDT")
AUTO_TRADE_SYMBOLS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT")
TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]

AUTO_TRADE_NOTIONAL_USD = 1000.0
AUTO_TRADE_LEVERAGE = 20

S = requests.Session()
S.headers.update({"User-Agent": "BTC-AI-Level-Detector-Web/4.38"})

CANDLE_CACHE = {}
CACHE_TS = {}
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_state.json")
STATE_LOCK = threading.Lock()


def nfmt(v):
    if v is None or not np.isfinite(v):
        return "—"
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.1f}"
    if abs(v) >= 10:
        return f"{v:,.2f}"
    if abs(v) >= 0.1:
        return f"{v:,.4f}"
    return f"{v:,.5f}"


SPOT_BASES = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]

SYMBOL_TO_CG = {
    "BTCUSDT": "bitcoin",
    "ETHUSDT": "ethereum",
    "AVAXUSDT": "avalanche-2",
    "XAUUSDT": "tether-gold",
}

TF_TO_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def _http_get_json(url, params=None):
    r = S.get(url, params=params, timeout=12)
    r.raise_for_status()
    return r.json()


def get_json(path, params=None):
    last_err = None
    for _ in range(2):
        try:
            return _http_get_json(API + path, params=params)
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise last_err


def _spot_price(symbol):
    for base in SPOT_BASES:
        try:
            data = _http_get_json(f"{base}/api/v3/ticker/price", {"symbol": symbol})
            if data and "price" in data and float(data["price"]) > 0:
                return float(data["price"])
        except Exception:
            continue
    cg_id = SYMBOL_TO_CG.get(symbol)
    if cg_id:
        try:
            data = _http_get_json(
                "https://api.coingecko.com/api/v3/simple/price",
                {"ids": cg_id, "vs_currencies": "usd"},
            )
            val = float(data.get(cg_id, {}).get("usd", 0.0))
            if val > 0:
                return val
        except Exception:
            pass
    raise RuntimeError(f"Unable to fetch price for {symbol}")


def _spot_klines(symbol, tf, limit=300):
    names = ["ot", "open", "high", "low", "close", "volume", "ct", "qv", "trades", "taker_buy", "taker_qv", "ignore"]
    for base in SPOT_BASES:
        try:
            raw = _http_get_json(
                f"{base}/api/v3/klines",
                {"symbol": symbol, "interval": tf, "limit": min(1000, max(50, int(limit)))},
            )
            if raw:
                d = pd.DataFrame(raw, columns=names)
                d = d.drop_duplicates(subset=["ot"]).sort_values("ot").reset_index(drop=True)
                for c in ["open", "high", "low", "close", "volume", "taker_buy", "qv"]:
                    d[c] = pd.to_numeric(d[c], errors="coerce")
                d["time"] = pd.to_datetime(d["ot"], unit="ms", utc=True).dt.tz_convert(None)
                return d
        except Exception:
            continue
    px = _spot_price(symbol)
    sec = TF_TO_SECONDS.get(tf, 3600)
    n = min(120, max(30, int(limit)))
    now_ms = int(time.time() * 1000)
    step_ms = sec * 1000
    rng = np.random.default_rng(abs(hash((symbol, tf))) % (2**32))
    rets = rng.normal(0.0, 0.0012, size=n)
    closes = px * np.exp(np.cumsum(rets) - np.sum(rets))
    rows = []
    for i in range(n):
        c_val = float(closes[i])
        o_val = float(closes[i - 1]) if i > 0 else c_val
        spread = abs(c_val - o_val) + c_val * 0.0006
        h_val = max(o_val, c_val) + spread * 0.6
        l_val = min(o_val, c_val) - spread * 0.6
        ot_val = now_ms - (n - i) * step_ms
        rows.append([ot_val, o_val, h_val, l_val, c_val, 100.0, ot_val + step_ms - 1, 100000.0, 10, 50.0, 50000.0, 0])
    d = pd.DataFrame(rows, columns=names)
    d["time"] = pd.to_datetime(d["ot"], unit="ms", utc=True).dt.tz_convert(None)
    return d


def _fetch_raw_klines(symbol, tf, limit, end_time=None):
    names = ["ot", "open", "high", "low", "close", "volume", "ct", "qv", "trades", "taker_buy", "taker_qv", "ignore"]
    try:
        batches = []
        remaining = limit
        cur_end = end_time
        while remaining > 0:
            batch_size = min(1500, remaining)
            params = {"symbol": symbol, "interval": tf, "limit": batch_size}
            if cur_end is not None:
                params["endTime"] = cur_end
            raw = get_json("/fapi/v1/klines", params)
            if not raw:
                break
            batches.append(raw)
            remaining -= len(raw)
            if len(raw) < batch_size:
                break
            cur_end = int(raw[0][0]) - 1
        if batches:
            merged = []
            for b in reversed(batches):
                merged.extend(b)
            d = pd.DataFrame(merged, columns=names)
            d = d.drop_duplicates(subset=["ot"]).sort_values("ot").reset_index(drop=True)
            for c in ["open", "high", "low", "close", "volume", "taker_buy", "qv"]:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d["time"] = pd.to_datetime(d["ot"], unit="ms", utc=True).dt.tz_convert(None)
            return d
    except Exception:
        pass
    return _spot_klines(symbol, tf, limit=limit)


def candles(tf, limit=1200, symbol=None):
    symbol = symbol or DEFAULT_SYMBOL
    key = (symbol, tf)
    now = time.time()
    cached = CANDLE_CACHE.get(key)
    last_ts = CACHE_TS.get(key, 0)
    if cached is not None and len(cached) >= min(limit, 60):
        if now - last_ts < 12:
            return cached.tail(limit).reset_index(drop=True).copy()
        recent = _fetch_raw_klines(symbol, tf, limit=120)
        if not recent.empty:
            combined = pd.concat([cached, recent], ignore_index=True)
            combined = combined.drop_duplicates(subset=["ot"], keep="last").sort_values("ot").tail(limit).reset_index(drop=True)
            CANDLE_CACHE[key] = combined
            CACHE_TS[key] = now
            return combined.copy()
    d = _fetch_raw_klines(symbol, tf, limit=limit)
    if not d.empty:
        CANDLE_CACHE[key] = d.tail(limit).reset_index(drop=True)
        CACHE_TS[key] = now
    return d.copy()


def market_snapshot(symbol=None):
    symbol = symbol or DEFAULT_SYMBOL
    try:
        p = get_json("/fapi/v1/ticker/price", {"symbol": symbol})
        px = float(p["price"])
        mark = px
        funding = 0.0
        oi = 0.0
        try:
            prem = get_json("/fapi/v1/premiumIndex", {"symbol": symbol})
            mark = float(prem.get("markPrice", px))
            funding = float(prem.get("lastFundingRate", 0.0))
        except Exception:
            pass
        try:
            oi_res = get_json("/fapi/v1/openInterest", {"symbol": symbol})
            oi = float(oi_res.get("openInterest", 0.0))
        except Exception:
            pass
        return {"symbol": symbol, "price": px, "mark": mark, "funding": funding, "oi": oi}
    except Exception:
        px = _spot_price(symbol)
        return {"symbol": symbol, "price": px, "mark": px, "funding": 0.0, "oi": 0.0}


def indicators(d):
    d = d.copy()
    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
    prev = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["atr_pct"] = d["atr"] / d.close
    return d


def confirmed_pivots(d, left=3, right=3):
    highs, lows = [], []
    h, l = d.high.to_numpy(), d.low.to_numpy()
    last_closed = len(d) - 2
    for i in range(left, last_closed - right + 1):
        hw, lw = h[i - left:i + right + 1], l[i - left:i + right + 1]
        if h[i] == hw.max() and np.count_nonzero(hw == h[i]) == 1:
            highs.append({"i": i, "p": float(h[i]), "t": d.time.iloc[i]})
        if l[i] == lw.min() and np.count_nonzero(lw == l[i]) == 1:
            lows.append({"i": i, "p": float(l[i]), "t": d.time.iloc[i]})
    return highs, lows


def merge_price_clusters(items, tolerance):
    groups = []
    for item in sorted(items, key=lambda x: x["p"]):
        if groups and item["p"] - np.median([x["p"] for x in groups[-1]]) <= tolerance:
            groups[-1].append(item)
        else:
            groups.append([item])
    out = []
    for g in groups:
        by_time = sorted(g, key=lambda x: x["i"])
        independent, last_i = [], -10_000
        min_separation = 4
        for item in by_time:
            if item["i"] - last_i >= min_separation:
                independent.append(item)
                last_i = item["i"]
        vals = [x["p"] for x in g]
        out.append({
            "mid": float(np.median(vals)),
            "low": float(min(vals)),
            "high": float(max(vals)),
            "touches": len(independent),
            "pivot_count": len(g),
            "last_i": max(x["i"] for x in g),
            "first_i": min(x["i"] for x in g),
        })
    return out


def _reaction_zone(d, pivot, side, atr):
    i = pivot["i"]
    row = d.iloc[i]
    if side == "Resistance":
        lo, hi = float(max(row.open, row.close)), float(row.high)
    else:
        lo, hi = float(row.low), float(min(row.open, row.close))
    pad = max(atr * 0.035, float(row.close) * 0.00004)
    if hi - lo < atr * 0.10:
        if side == "Resistance":
            lo = max(float(row.low), hi - atr * 0.10)
        else:
            hi = min(float(row.high), lo + atr * 0.10)
    return max(0.0, lo - pad), hi + pad


def _zone_reaction_stats(d, lo, hi, pivot_i, side, atr, live_price=None):
    end = len(d) - 2
    touches, reactions, invalid = 0, [], False
    last_touch = -10_000
    highs, lows = d.high.to_numpy(), d.low.to_numpy()
    closes, opens = d.close.to_numpy(), d.open.to_numpy()
    volumes = d.volume.to_numpy()
    vol_ref = float(np.nanmedian(volumes[max(0, pivot_i - 30):pivot_i + 1])) if len(volumes) else 0.0
    ref_price = float(live_price) if live_price is not None and np.isfinite(live_price) and live_price > 0 else float(closes[end])
    for j in range(pivot_i + 2, end + 1):
        if side == "Resistance":
            hard_break = closes[j] > hi + atr * 0.45 and ref_price > hi + atr * 3.5
            sustained_break = (
                closes[j] > hi + atr * 0.35
                and (j + 1 <= end and closes[j + 1] > hi + atr * 0.30)
                and ref_price > hi + atr * 3.5
            )
            if hard_break or sustained_break:
                invalid = True
                break
        if side == "Support":
            hard_break = closes[j] < lo - atr * 1.25 and ref_price < lo - atr * 4.5
            sustained_break = (
                closes[j] < lo - atr * 0.25
                and (j + 1 <= end and closes[j + 1] < lo - atr * 0.25)
                and ref_price <= hi
            )
            if hard_break or sustained_break:
                invalid = True
                break
        intersects = lows[j] <= hi and highs[j] >= lo
        if not intersects or j - last_touch < 3:
            continue
        last_touch = j
        touches += 1
        future_end = min(end, j + 5)
        if side == "Resistance":
            rejected = closes[j] < lo and (max(highs[j:future_end + 1]) - closes[future_end]) >= atr * 0.45
            wick = max(0.0, highs[j] - max(opens[j], closes[j]))
        else:
            rejected = closes[j] > hi and (closes[future_end] - min(lows[j:future_end + 1])) >= atr * 0.45
            wick = max(0.0, min(opens[j], closes[j]) - lows[j])
        vol_factor = min(1.5, volumes[j] / vol_ref) if vol_ref > 0 else 1.0
        reactions.append((1.0 if rejected else 0.0) + min(1.0, wick / max(atr, 1e-9)) * 0.35 + min(0.5, vol_factor * 0.20))
    return touches, reactions, invalid


def _cluster_zone_candidates(candidates, tolerance):
    out = []
    for side in ("Support", "Resistance"):
        items = sorted([z for z in candidates if z["kind"] == side], key=lambda z: z["mid"])
        groups = []
        for z in items:
            if groups and z["low"] <= groups[-1]["high"] + tolerance:
                g = groups[-1]
                if z["mid"] - g["mid"] <= tolerance * 1.8:
                    g["members"].append(z)
                    g["low"] = min(g["low"], z["low"])
                    g["high"] = max(g["high"], z["high"])
                    g["mid"] = float(np.median([m["mid"] for m in g["members"]]))
                    continue
            groups.append({"kind": side, "low": z["low"], "high": z["high"], "mid": z["mid"], "members": [z]})
        for g in groups:
            ms = g["members"]
            touches = sum(m["touches"] for m in ms)
            reactions = sum(m["reaction_score"] for m in ms)
            recency = max(m["recency"] for m in ms)
            prominence = max(m["prominence"] for m in ms)
            score = min(100, int(22 + min(len(ms), 4) * 7 + min(touches, 5) * 6 +
                              min(reactions, 5) * 5 + recency * 12 + prominence * 8))
            g.update({
                "touches": touches,
                "pivot_count": len(ms),
                "reaction_score": round(reactions, 1),
                "age": min(m["age"] for m in ms),
                "recency": recency,
                "strength": score,
                "grade": "MAJOR" if score >= 82 else ("STRONG" if score >= 65 else "NORMAL"),
                "atr": float(np.median([m["atr"] for m in ms])),
                "tf_source_width": g["high"] - g["low"],
                "last_i": max(m["last_i"] for m in ms),
            })
            out.append(g)
    return out


def analyze(d, live_price, tf="15m"):
    d = indicators(d)
    if len(d) < 12:
        return {
            "df": d, "price": live_price, "atr": live_price * 0.001, "ema20": live_price, "ema50": live_price,
            "bias": "NEUTRAL / MIXED", "structure": "Insufficient data", "choch": False, "bull_bos": False,
            "bear_bos": False, "sweep_high": False, "sweep_low": False,
            "zones": [], "supports": [], "resistances": [], "bsl": [], "ssl": [],
            "last_high": np.nan, "last_low": np.nan, "closed": live_price,
        }
    closed, prev_closed = d.iloc[-2], d.iloc[-3]
    atr = float(closed.atr) if pd.notna(closed.atr) else float((d.high - d.low).tail(14).mean())
    atr = max(atr, live_price * 0.0005)
    highs, lows = confirmed_pivots(d, left=3, right=3)
    fresh_highs, fresh_lows = confirmed_pivots(d, left=2, right=2)
    fresh_cut = max(0, len(d) - 80)

    def _merge_pivots(base_pivs, fresh_pivs):
        merged_map = {p["i"]: dict(p, fresh=False) for p in base_pivs}
        for fp in fresh_pivs:
            if fp["i"] >= fresh_cut and fp["i"] not in merged_map:
                merged_map[fp["i"]] = dict(fp, fresh=True)
        return [merged_map[k] for k in sorted(merged_map.keys())]

    highs = _merge_pivots(highs, fresh_highs)
    lows = _merge_pivots(lows, fresh_lows)

    if tf == "1m":
        lookback_bars, support_age_cap = 360, 240
    elif tf == "5m":
        lookback_bars, support_age_cap = 340, 240
    elif tf == "15m":
        lookback_bars, support_age_cap = 320, 240
    elif tf == "1h":
        lookback_bars, support_age_cap = 600, 420
    elif tf == "4h":
        lookback_bars, support_age_cap = 720, 600
    else:
        lookback_bars, support_age_cap = 400, 365

    recent_cut = max(0, len(d) - lookback_bars)
    res_pivots = [(p, "Resistance") for p in highs if p["i"] >= recent_cut][-140:]
    sup_pivots = [(p, "Support") for p in lows if p["i"] >= recent_cut][-140:]
    pivots = sorted(res_pivots + sup_pivots, key=lambda x: x[0]["i"])
    candidates = []
    for p, side in pivots[-280:]:
        pivot_atr = float(d.atr.iloc[p["i"]]) if pd.notna(d.atr.iloc[p["i"]]) else atr
        pivot_atr = max(pivot_atr, float(d.close.iloc[p["i"]]) * 0.00035)
        lo, hi = _reaction_zone(d, p, side, pivot_atr)
        touches, reactions, invalid = _zone_reaction_stats(d, lo, hi, p["i"], side, pivot_atr, live_price=live_price)
        if invalid:
            continue
        age = max(0, (len(d) - 2) - p["i"])
        if side == "Support" and age > support_age_cap:
            continue
        recency = max(0.10, 1.0 - age / max(lookback_bars, 1))
        a = max(0, p["i"] - 8)
        b = min(len(d) - 1, p["i"] + 9)
        if side == "Resistance":
            local_base = float(np.nanmin(d.low.iloc[a:b + 1]))
            prominence = min(1.0, max(0.0, (p["p"] - local_base) / (atr * 2.5)))
        else:
            local_top = float(np.nanmax(d.high.iloc[a:b + 1]))
            prominence = min(1.0, max(0.0, (local_top - p["p"]) / (atr * 2.5)))
        if touches == 0 and age > 90 and prominence < 0.40:
            continue
        candidates.append({
            "kind": side, "low": lo, "high": hi, "mid": (lo + hi) / 2,
            "touches": touches, "reaction_score": sum(reactions), "age": age,
            "recency": recency, "prominence": prominence, "last_i": p["i"], "atr": pivot_atr,
        })

    tolerance = max(atr * 0.12, live_price * 0.00012)
    zones = _cluster_zone_candidates(candidates, tolerance)
    support_cap = live_price * 0.025
    resistance_cap = max(atr * 22.0, live_price * 0.07)
    supports = sorted(
        [z for z in zones if z["kind"] == "Support" and z["low"] <= live_price + atr * 0.20 and abs(live_price - z["mid"]) <= support_cap],
        key=lambda z: (abs(live_price - z["mid"]), -z["strength"]),
    )[:6]
    resistances = sorted(
        [z for z in zones if z["kind"] == "Resistance" and z["high"] >= live_price - atr * 0.20 and abs(z["mid"] - live_price) <= resistance_cap],
        key=lambda z: (abs(live_price - z["mid"]), -z["strength"]),
    )[:6]
    zones = supports + resistances

    e20, e50, c = float(closed.ema20), float(closed.ema50), float(closed.close)
    if c > e20 > e50:
        bias = "BULLISH"
    elif c < e20 < e50:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL / MIXED"

    last_hi = highs[-1]["p"] if highs else np.nan
    last_lo = lows[-1]["p"] if lows else np.nan
    bull_bos = np.isfinite(last_hi) and float(prev_closed.close) <= last_hi < c
    bear_bos = np.isfinite(last_lo) and float(prev_closed.close) >= last_lo > c
    prior_bias = "BULLISH" if float(prev_closed.close) > float(prev_closed.ema20) > float(prev_closed.ema50) else (
        "BEARISH" if float(prev_closed.close) < float(prev_closed.ema20) < float(prev_closed.ema50) else "MIXED"
    )
    if bull_bos:
        structure = "Bullish BOS"
    elif bear_bos:
        structure = "Bearish BOS"
    elif np.isfinite(last_hi) and c > last_hi:
        structure = "Above last swing high"
    elif np.isfinite(last_lo) and c < last_lo:
        structure = "Below last swing low"
    else:
        structure = "Range / mixed structure"

    choch = (bull_bos and prior_bias == "BEARISH") or (bear_bos and prior_bias == "BULLISH")
    sweep_high = bool(np.isfinite(last_hi) and float(closed.high) > last_hi and c < last_hi)
    sweep_low = bool(np.isfinite(last_lo) and float(closed.low) < last_lo and c > last_lo)

    tol = max(atr * 0.18, live_price * 0.0002)
    hclusters = merge_price_clusters([{"i": x["i"], "p": x["p"]} for x in highs if x["i"] >= recent_cut], tol)
    lclusters = merge_price_clusters([{"i": x["i"], "p": x["p"]} for x in lows if x["i"] >= recent_cut], tol)
    bsl = sorted([z for z in hclusters if z["touches"] >= 2 and (len(d) - 2 - z["last_i"]) <= 160], key=lambda z: (z["touches"], z["last_i"]), reverse=True)[:3]
    ssl = sorted([z for z in lclusters if z["touches"] >= 2 and (len(d) - 2 - z["last_i"]) <= 160], key=lambda z: (z["touches"], z["last_i"]), reverse=True)[:3]

    return {
        "df": d, "price": live_price, "atr": atr, "ema20": e20, "ema50": e50,
        "bias": bias, "structure": structure, "choch": choch, "bull_bos": bull_bos,
        "bear_bos": bear_bos, "sweep_high": sweep_high, "sweep_low": sweep_low,
        "zones": zones, "supports": supports, "resistances": resistances,
        "bsl": bsl, "ssl": ssl, "last_high": last_hi, "last_low": last_lo, "closed": c,
    }


def build_mtf_levels(data, live_price):
    weights = {"1m": 0.5, "5m": 0.75, "15m": 1.0, "1h": 1.5, "4h": 2.0, "1d": 2.5}
    items = []
    for tf, result in data.items():
        for z in result.get("zones", []):
            items.append({
                "tf": tf, "kind": z["kind"], "mid": float(z["mid"]), "low": float(z["low"]),
                "high": float(z["high"]), "touches": int(z["touches"]),
                "strength": int(z["strength"]), "atr": float(z.get("atr", result["atr"])),
                "weight": weights.get(tf, 1.0), "reaction_score": float(z.get("reaction_score", 0)),
            })
    combined = []
    for kind in ("Support", "Resistance"):
        side = sorted([x for x in items if x["kind"] == kind], key=lambda x: x["mid"])
        groups = []
        for x in side:
            tol = max(min(x["atr"], float(np.median([y["atr"] for y in groups[-1]]))) * 0.08, live_price * 0.00008) if groups else 0
            if groups and x["low"] <= max(y["high"] for y in groups[-1]) + tol:
                groups[-1].append(x)
            else:
                groups.append([x])
        for group in groups:
            by_tf = {}
            for x in group:
                old = by_tf.get(x["tf"])
                if old is None or (x["strength"], x["touches"]) > (old["strength"], old["touches"]):
                    by_tf[x["tf"]] = x
            chosen = list(by_tf.values())
            total = sum(x["weight"] for x in chosen)
            mid = sum(x["mid"] * x["weight"] for x in chosen) / max(total, 1e-9)
            lows = [x["low"] for x in chosen]
            highs = [x["high"] for x in chosen]
            raw_lo, raw_hi = min(lows), max(highs)
            atr = float(np.median([x["atr"] for x in chosen]))
            max_width = max(atr * 0.85, live_price * 0.0007)
            if raw_hi - raw_lo > max_width:
                half = max_width / 2
                lo, hi = mid - half, mid + half
            else:
                lo, hi = raw_lo, raw_hi
            tfs = [tf for tf in TIMEFRAMES if tf in by_tf]
            touches = sum(x["touches"] for x in chosen)
            avg_strength = sum(x["strength"] * x["weight"] for x in chosen) / max(total, 1e-9)
            reaction = sum(x["reaction_score"] for x in chosen)
            htf_count = sum(1 for tf in tfs if tf in ("1h", "4h", "1d"))
            score = min(100, int(avg_strength * 0.48 + min(touches, 8) * 3 + min(reaction, 5) * 2 + min(total, 8) * 2))
            grade = "MAJOR" if (len(tfs) >= 2 and htf_count >= 1 and score >= 70) or ("1d" in tfs and score >= 74) else (
                "STRONG" if htf_count >= 1 or score >= 68 else "NORMAL"
            )
            combined.append({
                "kind": kind, "mid": mid, "low": lo, "high": hi, "timeframes": tfs,
                "tf_label": "/".join(tfs), "touches": touches, "score": score, "grade": grade,
                "distance": abs(mid - live_price), "atr": atr, "reaction_score": round(reaction, 1),
            })
    return sorted(combined, key=lambda z: (z["distance"], -z["score"]))


def trade_plan(a):
    p, atr = a["price"], a["atr"]
    bar = a["df"].iloc[-2]
    if a["bias"] == "BEARISH" and a["resistances"]:
        z = a["resistances"][0]
        lo, hi = z["low"] - 0.12 * atr, z["high"] + 0.12 * atr
        entry = (lo + hi) / 2
        reject = float(bar.high) >= lo and float(bar.close) < float(bar.open) and float(bar.close) < z["mid"]
        if lo <= p <= hi and reject:
            sl = hi + 0.45 * atr
            risk = sl - entry
            return {
                "side": "SHORT", "status": "CONFIRMED REJECTION (rule-based)", "entry": [lo, hi],
                "plan_price": entry,
                "sl": sl, "tps": [entry - risk, entry - 1.5 * risk, entry - 2 * risk, entry - 3 * risk],
                "note": "Bearish trend + closed-candle rejection at nearest resistance.",
            }
        return {
            "side": "SHORT WATCH", "status": "WAIT FOR RETEST", "entry": [lo, hi],
            "plan_price": entry, "sl": None, "tps": [],
            "note": "Wait for price to revisit resistance and print a confirmed bearish rejection.",
        }
    if a["bias"] == "BULLISH" and a["supports"]:
        z = a["supports"][0]
        lo, hi = z["low"] - 0.12 * atr, z["high"] + 0.12 * atr
        entry = (lo + hi) / 2
        reject = float(bar.low) <= hi and float(bar.close) > float(bar.open) and float(bar.close) > z["mid"]
        if lo <= p <= hi and reject:
            sl = lo - 0.45 * atr
            risk = entry - sl
            return {
                "side": "LONG", "status": "CONFIRMED REJECTION (rule-based)", "entry": [lo, hi],
                "plan_price": entry,
                "sl": sl, "tps": [entry + risk, entry + 1.5 * risk, entry + 2 * risk, entry + 3 * risk],
                "note": "Bullish trend + closed-candle rejection at nearest support.",
            }
        return {
            "side": "LONG WATCH", "status": "WAIT FOR RETEST", "entry": [lo, hi],
            "plan_price": entry, "sl": None, "tps": [],
            "note": "Wait for price to revisit support and print a confirmed bullish rejection.",
        }
    return {
        "side": "WAIT", "status": "NO SETUP", "entry": None, "plan_price": None, "sl": None, "tps": [],
        "note": "Mixed trend or no nearby zone. No forced trade.",
    }


def build_ls_plan_lines(p15, active=None):
    """
    Exact same logic as trade_plan() / auto-buy setup:
    - Where auto-buy/plan targets LONG (BULLISH + nearest support), returns long_line.
    - Where auto-buy/plan targets SHORT (BEARISH + nearest resistance), returns short_line.
    """
    long_line = None
    short_line = None

    for src_name, src in (("15m", p15), ("active", active)):
        if not src or src.get("df") is None or len(src["df"]) < 5:
            continue
        plan = trade_plan(src)
        side = plan.get("side", "")
        price = plan.get("plan_price")
        if price is None and plan.get("entry"):
            price = float(sum(plan["entry"]) / 2.0)
        if price is not None:
            if "LONG" in side and long_line is None:
                long_line = {
                    "price": float(price),
                    "entry": plan.get("entry"),
                    "status": plan.get("status"),
                    "source": src_name,
                    "label": f"LONG PLAN ({src_name})",
                }
            elif "SHORT" in side and short_line is None:
                short_line = {
                    "price": float(price),
                    "entry": plan.get("entry"),
                    "status": plan.get("status"),
                    "source": src_name,
                    "label": f"SHORT PLAN ({src_name})",
                }

    return {"long": long_line, "short": short_line}


def evaluate_15m_auto_signal(sym, p15):
    if not p15 or p15.get("df") is None or len(p15["df"]) < 5:
        return None
    plan = trade_plan(p15)
    side = plan.get("side", "")
    status = plan.get("status", "")
    if side not in ("LONG", "SHORT") or "CONFIRMED" not in status:
        return None
    df15 = p15["df"]
    closed_bar = df15.iloc[-2]
    closed_ot = int(closed_bar["ot"]) if "ot" in df15.columns else len(df15)
    price = float(p15.get("price", 0.0))
    if price <= 0:
        return None
    sl_val = plan.get("sl")
    tps_list = plan.get("tps") or []
    tp1_val = float(tps_list[0]) if len(tps_list) > 0 else None
    sl_float = float(sl_val) if sl_val is not None else None
    qty = AUTO_TRADE_NOTIONAL_USD / price
    return {
        "symbol": sym,
        "side": side,
        "order_side": "BUY" if side == "LONG" else "SELL",
        "price": price,
        "qty": qty,
        "leverage": AUTO_TRADE_LEVERAGE,
        "sl": sl_float,
        "tp": tp1_val,
        "signal_key": f"{sym}:{side}:{closed_ot}",
        "detail": f"15m {side} CONFIRMED @ {nfmt(price)} | $1,000 @ 20x",
    }


class PaperTradingEngine:
    def __init__(self, initial_balance=100_000.0, maint_margin_rate=0.005):
        self.initial_balance = float(initial_balance)
        self.maint_margin_rate = float(maint_margin_rate)
        self.reset(initial_balance, save=False)
        self.load_state()

    def save_state(self):
        try:
            payload = {
                "initial_balance": self.initial_balance,
                "cash_balance": self.cash_balance,
                "realized_pnl": self.realized_pnl,
                "positions": self.positions,
                "pending_orders": self.pending_orders,
                "history": self.history,
                "order_history": self.order_history,
                "balance_history": self.balance_history,
                "activity_log": self.activity_log,
                "triggered_signals": list(self.triggered_signals)[-200:],
                "auto_trade_enabled": self.auto_trade_enabled,
                "next_id": self._next_id,
            }
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

    def load_state(self):
        if not os.path.exists(STATE_FILE):
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.initial_balance = float(data.get("initial_balance", 100_000.0))
            self.cash_balance = float(data.get("cash_balance", self.initial_balance))
            self.realized_pnl = float(data.get("realized_pnl", 0.0))
            self.positions = data.get("positions", [])
            self.pending_orders = data.get("pending_orders", [])
            self.history = data.get("history", [])
            self.order_history = data.get("order_history", [])
            self.balance_history = data.get("balance_history", [])
            self.activity_log = data.get("activity_log", [])
            self.triggered_signals = set(data.get("triggered_signals", []))
            self.auto_trade_enabled = bool(data.get("auto_trade_enabled", True))
            self._next_id = int(data.get("next_id", 1))
        except Exception:
            pass

    def reset(self, initial_balance=None, save=True):
        if initial_balance is not None:
            self.initial_balance = float(initial_balance)
        self.cash_balance = float(self.initial_balance)
        self.realized_pnl = 0.0
        self.positions = []
        self.pending_orders = []
        self.history = []
        self.order_history = []
        self.balance_history = []
        self.activity_log = []
        self.triggered_signals = set()
        self.auto_trade_enabled = True
        self._next_id = 1
        self._record_balance(0.0, "RESET / INIT", f"Initial balance ${self.initial_balance:,.2f}")
        self._log_activity("ACCOUNT", f"Demo account initialized with ${self.initial_balance:,.2f}")
        if save:
            self.save_state()

    def _log_activity(self, category, message):
        self.activity_log.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"),
            "category": category,
            "message": message,
        })
        self.activity_log = self.activity_log[:120]

    def _record_balance(self, delta, event, note=""):
        self.balance_history.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"),
            "event": event,
            "delta": float(delta),
            "balance": float(self.cash_balance),
            "note": note,
        })
        self.balance_history = self.balance_history[:120]

    def _record_order_event(self, oid, symbol, side, order_type, qty, price, status, tp=None, sl=None):
        self.order_history.insert(0, {
            "id": oid,
            "time": datetime.now().strftime("%H:%M:%S"),
            "symbol": symbol,
            "side": side,
            "order_type": order_type,
            "qty": float(qty),
            "price": float(price),
            "status": status,
            "tp": tp,
            "sl": sl,
        })
        self.order_history = self.order_history[:120]

    def _gen_id(self, prefix):
        oid = f"{prefix}-{self._next_id:04d}"
        self._next_id += 1
        return oid

    def position_pnl(self, pos, cur_price):
        side_mult = 1.0 if pos["side"] == "BUY" else -1.0
        return side_mult * (float(cur_price) - float(pos["entry_price"])) * float(pos["qty"])

    def liquidation_price(self, pos):
        qty = float(pos.get("qty", 0.0))
        entry = float(pos.get("entry_price", 0.0))
        margin = float(pos.get("margin", 0.0))
        if qty <= 0 or entry <= 0:
            return None
        mmr = float(pos.get("mmr", self.maint_margin_rate))
        notional = entry * qty
        buffer_val = max(0.0, margin - mmr * notional)
        price_delta = buffer_val / qty
        if pos["side"] == "BUY":
            return max(0.0, entry - price_delta)
        return entry + price_delta

    def total_unrealized_pnl(self, prices_by_symbol):
        tot = 0.0
        for p in self.positions:
            cp = prices_by_symbol.get(p["symbol"], p["entry_price"])
            tot += self.position_pnl(p, cp)
        return tot

    def total_margin_locked(self):
        return sum(p["margin"] for p in self.positions) + sum(o["margin"] for o in self.pending_orders)

    def equity(self, prices_by_symbol):
        return self.cash_balance + self.total_margin_locked() + self.total_unrealized_pnl(prices_by_symbol)

    def place_order(self, symbol, side, order_type, qty, leverage, market_price, limit_price=None, tp=None, sl=None):
        side = side.upper()
        order_type = order_type.upper()
        qty = float(qty)
        leverage = max(1, min(125, int(leverage)))
        market_price = float(market_price)
        if qty <= 0 or market_price <= 0:
            return False, "Invalid order quantity or price."
        exec_price = market_price if order_type == "MARKET" else float(limit_price or 0.0)
        if exec_price <= 0:
            return False, "Invalid limit price."
        notional = qty * exec_price
        margin_req = notional / leverage
        if margin_req > self.cash_balance + 1e-6:
            return False, f"Insufficient balance. Need ${margin_req:,.2f}, Avail ${self.cash_balance:,.2f}"
        tp_val = float(tp) if tp not in (None, "", 0) and float(tp) > 0 else None
        sl_val = float(sl) if sl not in (None, "", 0) and float(sl) > 0 else None

        if order_type == "LIMIT":
            oid = self._gen_id("ORD")
            self.cash_balance -= margin_req
            self.pending_orders.append({
                "id": oid, "symbol": symbol, "side": side, "order_type": "LIMIT",
                "qty": qty, "leverage": leverage, "limit_price": exec_price,
                "margin": margin_req, "tp": tp_val, "sl": sl_val,
                "created_at": datetime.now().strftime("%H:%M:%S"),
            })
            self._record_order_event(oid, symbol, side, "LIMIT", qty, exec_price, "OPEN / WORKING", tp_val, sl_val)
            self._record_balance(-margin_req, "LIMIT MARGIN", f"{oid} {symbol} {side} {qty:g} @ {nfmt(exec_price)}")
            self._log_activity("ORDER", f"Placed LIMIT {side} {symbol} {qty:g} @ {nfmt(exec_price)} ({leverage}x)")
            self.save_state()
            return True, f"Limit {side} order {oid} placed @ {nfmt(exec_price)}"

        pid = self._gen_id("POS")
        self.cash_balance -= margin_req
        self.positions.append({
            "id": pid, "symbol": symbol, "side": side, "qty": qty, "leverage": leverage,
            "entry_price": exec_price, "margin": margin_req, "tp": tp_val, "sl": sl_val,
            "mmr": self.maint_margin_rate, "opened_at": datetime.now().strftime("%H:%M:%S"),
        })
        self._record_order_event(pid, symbol, side, "MARKET", qty, exec_price, "FILLED", tp_val, sl_val)
        self._record_balance(-margin_req, "POS MARGIN", f"{pid} {symbol} {side} {qty:g} @ {nfmt(exec_price)}")
        self._log_activity("FILL", f"Opened {side} {symbol} {qty:g} @ {nfmt(exec_price)} ({leverage}x)")
        self.save_state()
        return True, f"{side} position {pid} opened @ {nfmt(exec_price)} ({leverage}x)"

    def update_tp_sl(self, pos_id, tp=None, sl=None):
        for p in self.positions:
            if p["id"] == pos_id:
                p["tp"] = float(tp) if tp not in (None, "", 0) and float(tp) > 0 else None
                p["sl"] = float(sl) if sl not in (None, "", 0) and float(sl) > 0 else None
                self.save_state()
                return True, "TP / SL updated."
        return False, "Position not found."

    def add_margin(self, pos_id, extra_margin):
        extra_margin = float(extra_margin)
        if extra_margin <= 0 or extra_margin > self.cash_balance + 1e-6:
            return False, "Invalid margin amount or insufficient funds."
        for p in self.positions:
            if p["id"] == pos_id:
                self.cash_balance -= extra_margin
                p["margin"] = float(p["margin"]) + extra_margin
                self._log_activity("MARGIN", f"Added ${extra_margin:,.2f} margin to {pos_id}")
                self.save_state()
                return True, f"Added ${extra_margin:,.2f} margin."
        return False, "Position not found."

    def add_position_qty(self, pos_id, add_qty, market_price):
        add_qty = float(add_qty)
        market_price = float(market_price)
        if add_qty <= 0 or market_price <= 0:
            return False, "Invalid quantity."
        for p in self.positions:
            if p["id"] == pos_id:
                lev = int(p.get("leverage", 20))
                extra_margin = (add_qty * market_price) / lev
                if extra_margin > self.cash_balance + 1e-6:
                    return False, f"Need ${extra_margin:,.2f}, Avail ${self.cash_balance:,.2f}"
                old_qty = float(p["qty"])
                old_entry = float(p["entry_price"])
                new_qty = old_qty + add_qty
                new_entry = ((old_qty * old_entry) + (add_qty * market_price)) / new_qty
                self.cash_balance -= extra_margin
                p["qty"] = new_qty
                p["entry_price"] = new_entry
                p["margin"] = float(p["margin"]) + extra_margin
                self._log_activity("SCALE", f"Added {add_qty:g} to {pos_id} @ {nfmt(market_price)}")
                self.save_state()
                return True, f"Avg Entry updated to {nfmt(new_entry)}"
        return False, "Position not found."

    def close_position(self, pos_id, exit_price, reason="MANUAL"):
        for idx, p in enumerate(self.positions):
            if p["id"] == pos_id:
                pos = self.positions.pop(idx)
                pnl = self.position_pnl(pos, exit_price)
                self.realized_pnl += pnl
                returned_cash = max(0.0, float(pos["margin"]) + pnl)
                self.cash_balance += returned_cash
                self._record_balance(returned_cash, f"CLOSE ({reason})", f"{pos['symbol']} {pos['side']} PnL {pnl:+,.2f}")
                self._log_activity("CLOSE", f"Closed {pos['symbol']} {pos['side']} @ {nfmt(exit_price)} ({reason}) | PnL {pnl:+,.2f}")
                self.history.insert(0, {
                    "id": pos["id"], "symbol": pos["symbol"], "side": pos["side"],
                    "qty": pos["qty"], "leverage": pos["leverage"],
                    "entry_price": pos["entry_price"], "exit_price": float(exit_price),
                    "pnl": pnl, "reason": reason, "closed_at": datetime.now().strftime("%H:%M:%S"),
                })
                self.history = self.history[:60]
                self.save_state()
                return True, pnl
        return False, 0.0

    def cancel_order(self, order_id):
        for idx, o in enumerate(self.pending_orders):
            if o["id"] == order_id:
                rem = self.pending_orders.pop(idx)
                self.cash_balance += rem["margin"]
                self._record_order_event(rem["id"], rem["symbol"], rem["side"], "LIMIT", rem["qty"], rem["limit_price"], "CANCELED", rem.get("tp"), rem.get("sl"))
                self._record_balance(rem["margin"], "ORDER CANCELED", f"{rem['id']} {rem['symbol']} margin released")
                self._log_activity("ORDER", f"Canceled order {rem['id']}")
                self.save_state()
                return True
        return False

    def on_price_tick(self, prices_by_symbol):
        events = []
        still_pending = []
        changed = False
        for o in self.pending_orders:
            cp = prices_by_symbol.get(o["symbol"])
            if cp is None:
                still_pending.append(o)
                continue
            triggered = (o["side"] == "BUY" and cp <= o["limit_price"]) or (o["side"] == "SELL" and cp >= o["limit_price"])
            if triggered:
                pid = self._gen_id("POS")
                self.positions.append({
                    "id": pid, "symbol": o["symbol"], "side": o["side"], "qty": o["qty"],
                    "leverage": o["leverage"], "entry_price": o["limit_price"], "margin": o["margin"],
                    "tp": o["tp"], "sl": o["sl"], "mmr": self.maint_margin_rate,
                    "opened_at": datetime.now().strftime("%H:%M:%S"),
                })
                self._record_order_event(o["id"], o["symbol"], o["side"], "LIMIT", o["qty"], o["limit_price"], "FILLED", o.get("tp"), o.get("sl"))
                self._log_activity("FILL", f"Limit {o['id']} filled: {o['symbol']} {o['side']} @ {nfmt(o['limit_price'])}")
                events.append(f"Limit filled: {o['symbol']} {o['side']} @ {nfmt(o['limit_price'])}")
                changed = True
            else:
                still_pending.append(o)
        self.pending_orders = still_pending

        for p in list(self.positions):
            cp = prices_by_symbol.get(p["symbol"])
            if cp is None:
                continue
            liq = self.liquidation_price(p)
            tp, sl = p.get("tp"), p.get("sl")
            hit_reason = None
            if p["side"] == "BUY":
                if liq is not None and liq > 0 and cp <= liq:
                    hit_reason = "LIQ HIT"
                elif tp is not None and cp >= tp:
                    hit_reason = "TP HIT"
                elif sl is not None and cp <= sl:
                    hit_reason = "SL HIT"
            else:
                if liq is not None and cp >= liq:
                    hit_reason = "LIQ HIT"
                elif tp is not None and cp <= tp:
                    hit_reason = "TP HIT"
                elif sl is not None and cp >= sl:
                    hit_reason = "SL HIT"
            if hit_reason:
                ok, pnl = self.close_position(p["id"], cp, reason=hit_reason)
                if ok:
                    events.append(f"{hit_reason}: {p['symbol']} {p['side']} PnL {pnl:+,.2f}")
                    changed = True
        if changed:
            self.save_state()
        return events


paper_engine = PaperTradingEngine()
LATEST_PRICES = {}
LAST_BANNER = "AUTO-TRADE (15m $1000 @ 20x): Watching BTCUSDT, ETHUSDT, AVAXUSDT..."

app = FastAPI(title="AI Level Detector v4.38 Web")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrderReq(BaseModel):
    symbol: str
    side: str
    order_type: str = "MARKET"
    qty: float
    leverage: int = 20
    limit_price: Optional[float] = None
    tp: Optional[float] = None
    sl: Optional[float] = None


class TpSlReq(BaseModel):
    tp: Optional[float] = None
    sl: Optional[float] = None


class AddQtyReq(BaseModel):
    qty: float


class AddMarginReq(BaseModel):
    margin: float


def _run_background_auto_scan():
    global LAST_BANNER
    for sym in AUTO_TRADE_SYMBOLS:
        try:
            snap = market_snapshot(sym)
            lp = float(snap["price"])
            if lp > 0:
                LATEST_PRICES[sym] = lp
            df15 = candles("15m", limit=350, symbol=sym)
            p15 = analyze(df15, lp, tf="15m")
            with STATE_LOCK:
                evs = paper_engine.on_price_tick(LATEST_PRICES)
                if evs:
                    LAST_BANNER = "PAPER: " + " | ".join(evs[-2:])
                if paper_engine.auto_trade_enabled:
                    sig = evaluate_15m_auto_signal(sym, p15)
                    if sig and sig["signal_key"] not in paper_engine.triggered_signals:
                        paper_engine.triggered_signals.add(sig["signal_key"])
                        ok, msg = paper_engine.place_order(
                            symbol=sig["symbol"],
                            side=sig["order_side"],
                            order_type="MARKET",
                            qty=sig["qty"],
                            leverage=sig["leverage"],
                            market_price=sig["price"],
                            tp=sig["tp"],
                            sl=sig["sl"],
                        )
                        if ok:
                            LAST_BANNER = f"AUTO {sig['side']} {sig['symbol']} @ {nfmt(sig['price'])} ($1k @ 20x)"
                        else:
                            paper_engine.triggered_signals.discard(sig["signal_key"])
        except Exception:
            pass


async def background_loop():
    while True:
        await asyncio.to_thread(_run_background_auto_scan)
        await asyncio.sleep(25)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(background_loop())


def _serialize_paper():
    eq = paper_engine.equity(LATEST_PRICES)
    upnl = paper_engine.total_unrealized_pnl(LATEST_PRICES)
    mgn = paper_engine.total_margin_locked()
    pos_list = []
    for p in paper_engine.positions:
        cp = float(LATEST_PRICES.get(p["symbol"], p["entry_price"]))
        pnl = paper_engine.position_pnl(p, cp)
        m_used = max(float(p.get("margin", 0.0)), 1e-9)
        pos_list.append({
            **p,
            "last_price": cp,
            "liq_price": paper_engine.liquidation_price(p),
            "upnl": pnl,
            "upnl_pct": (pnl / m_used) * 100.0,
        })
    return {
        "cash_balance": paper_engine.cash_balance,
        "equity": eq,
        "unrealized_pnl": upnl,
        "realized_pnl": paper_engine.realized_pnl,
        "margin_locked": mgn,
        "available_funds": paper_engine.cash_balance,
        "auto_trade_enabled": paper_engine.auto_trade_enabled,
        "positions": pos_list,
        "pending_orders": paper_engine.pending_orders,
        "order_history": paper_engine.order_history[:30],
        "balance_history": paper_engine.balance_history[:30],
        "activity_log": paper_engine.activity_log[:40],
        "history": paper_engine.history[:30],
    }


@app.get("/api/market")
def api_market(symbol: str = "BTCUSDT", tf: str = "1h"):
    symbol = symbol.upper()
    if symbol not in ALLOWED_SYMBOLS:
        symbol = DEFAULT_SYMBOL
    if tf not in TIMEFRAMES:
        tf = "1h"

    snap = market_snapshot(symbol)
    live_price = float(snap["price"])
    LATEST_PRICES[symbol] = live_price

    tf_limits = {"1m": 320, "5m": 320, "15m": 360, "1h": 450, "4h": 360, "1d": 260}
    data = {}
    for t_item in TIMEFRAMES:
        df_t = candles(t_item, limit=tf_limits[t_item], symbol=symbol)
        data[t_item] = analyze(df_t, live_price, tf=t_item)

    mtf = build_mtf_levels(data, live_price)
    active = data[tf]
    plan_15m = trade_plan(data["15m"])
    ls_lines = build_ls_plan_lines(data["15m"], active)

    chart_df = active["df"].tail(220).copy()
    chart_candles = []
    ema20_pts = []
    ema50_pts = []
    for _, r in chart_df.iterrows():
        ts = int(r["ot"] // 1000)
        chart_candles.append({
            "time": ts,
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
        })
        if pd.notna(r["ema20"]):
            ema20_pts.append({"time": ts, "value": float(r["ema20"])})
        if pd.notna(r["ema50"]):
            ema50_pts.append({"time": ts, "value": float(r["ema50"])})

    sup_zones = sorted(
        [z for z in mtf if z["kind"] == "Support" and z["mid"] <= live_price * 1.02],
        key=lambda z: (z["distance"], -z["score"]),
    )[:3]
    res_zones = sorted(
        [z for z in mtf if z["kind"] == "Resistance" and z["mid"] >= live_price * 0.98],
        key=lambda z: (z["distance"], -z["score"]),
    )[:3]

    with STATE_LOCK:
        evs = paper_engine.on_price_tick(LATEST_PRICES)
        if evs:
            global LAST_BANNER
            LAST_BANNER = "PAPER: " + " | ".join(evs[-2:])
        paper_data = _serialize_paper()

    return {
        "symbol": symbol,
        "tf": tf,
        "banner": LAST_BANNER,
        "snapshot": snap,
        "bias": active["bias"],
        "structure": active["structure"],
        "ema20": active["ema20"],
        "ema50": active["ema50"],
        "atr": active["atr"],
        "sweep_high": active["sweep_high"],
        "sweep_low": active["sweep_low"],
        "mtf_bias": {t: data[t]["bias"] for t in TIMEFRAMES},
        "supports": sup_zones,
        "resistances": res_zones,
        "bsl": active["bsl"][:2],
        "ssl": active["ssl"][:2],
        "plan_15m": plan_15m,
        "ls_lines": ls_lines,
        "candles": chart_candles,
        "ema20_line": ema20_pts,
        "ema50_line": ema50_pts,
        "paper": paper_data,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
    }


@app.post("/api/paper/order")
def api_place_order(req: OrderReq):
    sym = req.symbol.upper()
    if sym not in ALLOWED_SYMBOLS:
        raise HTTPException(400, "Unsupported symbol")
    cp = float(LATEST_PRICES.get(sym, 0.0))
    if cp <= 0:
        snap = market_snapshot(sym)
        cp = float(snap["price"])
        LATEST_PRICES[sym] = cp
    with STATE_LOCK:
        ok, msg = paper_engine.place_order(
            symbol=sym,
            side=req.side,
            order_type=req.order_type,
            qty=req.qty,
            leverage=req.leverage,
            market_price=cp,
            limit_price=req.limit_price,
            tp=req.tp,
            sl=req.sl,
        )
        if not ok:
            raise HTTPException(400, msg)
        return {"ok": True, "message": msg, "paper": _serialize_paper()}


@app.post("/api/paper/position/{pos_id}/close")
def api_close_pos(pos_id: str):
    with STATE_LOCK:
        pos = next((p for p in paper_engine.positions if p["id"] == pos_id), None)
        if not pos:
            raise HTTPException(404, "Position not found")
        cp = float(LATEST_PRICES.get(pos["symbol"], pos["entry_price"]))
        ok, pnl = paper_engine.close_position(pos_id, cp, reason="MANUAL CLOSE")
        if not ok:
            raise HTTPException(400, "Failed to close")
        return {"ok": True, "pnl": pnl, "paper": _serialize_paper()}


@app.post("/api/paper/position/{pos_id}/tpsl")
def api_tpsl(pos_id: str, req: TpSlReq):
    with STATE_LOCK:
        ok, msg = paper_engine.update_tp_sl(pos_id, tp=req.tp, sl=req.sl)
        if not ok:
            raise HTTPException(404, msg)
        return {"ok": True, "message": msg, "paper": _serialize_paper()}


@app.post("/api/paper/position/{pos_id}/add_qty")
def api_add_qty(pos_id: str, req: AddQtyReq):
    with STATE_LOCK:
        pos = next((p for p in paper_engine.positions if p["id"] == pos_id), None)
        if not pos:
            raise HTTPException(404, "Position not found")
        cp = float(LATEST_PRICES.get(pos["symbol"], pos["entry_price"]))
        ok, msg = paper_engine.add_position_qty(pos_id, req.qty, cp)
        if not ok:
            raise HTTPException(400, msg)
        return {"ok": True, "message": msg, "paper": _serialize_paper()}


@app.post("/api/paper/position/{pos_id}/add_margin")
def api_add_margin(pos_id: str, req: AddMarginReq):
    with STATE_LOCK:
        ok, msg = paper_engine.add_margin(pos_id, req.margin)
        if not ok:
            raise HTTPException(400, msg)
        return {"ok": True, "message": msg, "paper": _serialize_paper()}


@app.post("/api/paper/order/{ord_id}/cancel")
def api_cancel_order(ord_id: str):
    with STATE_LOCK:
        if not paper_engine.cancel_order(ord_id):
            raise HTTPException(404, "Order not found")
        return {"ok": True, "paper": _serialize_paper()}


@app.post("/api/paper/toggle_auto")
def api_toggle_auto():
    with STATE_LOCK:
        paper_engine.auto_trade_enabled = not paper_engine.auto_trade_enabled
        paper_engine.save_state()
        return {"ok": True, "auto_trade_enabled": paper_engine.auto_trade_enabled, "paper": _serialize_paper()}


@app.get("/api/report")
def api_report(symbol: str = "BTCUSDT", tf: str = "1h"):
    symbol = symbol.upper()
    if symbol not in ALLOWED_SYMBOLS:
        symbol = DEFAULT_SYMBOL
    if tf not in TIMEFRAMES:
        tf = "1h"
    snap = market_snapshot(symbol)
    live_price = float(snap["price"])
    LATEST_PRICES[symbol] = live_price
    tf_limits = {"1m": 320, "5m": 320, "15m": 360, "1h": 450, "4h": 360, "1d": 260}
    data = {}
    for t_item in TIMEFRAMES:
        df_t = candles(t_item, limit=tf_limits[t_item], symbol=symbol)
        data[t_item] = analyze(df_t, live_price, tf=t_item)
    mtf = build_mtf_levels(data, live_price)
    active = data[tf]
    plan_15m = trade_plan(data["15m"])
    with STATE_LOCK:
        paper_data = _serialize_paper()
    return {
        "symbol": symbol,
        "tf": tf,
        "price": live_price,
        "bias": active["bias"],
        "structure": active["structure"],
        "ema20": active["ema20"],
        "ema50": active["ema50"],
        "atr": active["atr"],
        "sweep_high": active["sweep_high"],
        "sweep_low": active["sweep_low"],
        "mtf_bias": {t: data[t]["bias"] for t in TIMEFRAMES},
        "plan_15m": plan_15m,
        "supports": [z for z in mtf if z["kind"] == "Support"][:4],
        "resistances": [z for z in mtf if z["kind"] == "Resistance"][:4],
        "bsl": active["bsl"][:3],
        "ssl": active["ssl"][:3],
        "paper_summary": {
            "equity": paper_data["equity"],
            "available_funds": paper_data["available_funds"],
            "unrealized_pnl": paper_data["unrealized_pnl"],
            "realized_pnl": paper_data["realized_pnl"],
            "open_positions": len(paper_data["positions"]),
            "pending_orders": len(paper_data["pending_orders"]),
        },
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.post("/api/paper/reset")
def api_reset():
    with STATE_LOCK:
        paper_engine.reset(100_000.0)
        return {"ok": True, "paper": _serialize_paper()}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="theme-color" content="#0f1723" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>AI Level Detector v4.38 — Mobile Web</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #0b111a;
    --card: #121b27;
    --card2: #172333;
    --border: #25364d;
    --text: #e6eef8;
    --muted: #8ea3b8;
    --green: #18c28d;
    --red: #ff5c72;
    --blue: #38bdf8;
    --gold: #ffd166;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background: var(--bg); color: var(--text); padding-bottom: 74px; }
  .topbar {
    position: sticky; top: 0; z-index: 30;
    background: #0f1723; border-bottom: 1px solid var(--border);
    padding: 10px 12px; display: flex; justify-content: space-between; align-items: center;
  }
  .brand-wrap { display: flex; align-items: center; gap: 8px; }
  .logo-svg { flex-shrink: 0; border-radius: 8px; box-shadow: 0 0 12px rgba(56, 189, 248, 0.25); }
  .brand { font-weight: 800; font-size: 15px; letter-spacing: 0.3px; }
  .brand span { color: var(--blue); font-size: 11px; margin-left: 4px; }
  .live-price { font-family: monospace; font-weight: 700; font-size: 14px; color: var(--green); background: #162436; padding: 4px 8px; border-radius: 6px; border: 1px solid #294363; }
  .banner {
    background: #142233; border-bottom: 1px solid #26415e;
    padding: 6px 12px; font-size: 11px; font-family: monospace; color: var(--gold);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .controls {
    display: flex; gap: 6px; padding: 8px 10px; overflow-x: auto;
    background: var(--card); border-bottom: 1px solid var(--border);
  }
  select, button {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 10px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .btn-buy { background: #15805d; border-color: #1ca377; color: #fff; }
  .btn-sell { background: #c53747; border-color: #e04859; color: #fff; }
  .btn-auto-on { background: #0e4f70; border-color: var(--blue); color: var(--blue); }
  .section { padding: 10px; display: none; }
  .section.active { display: block; }
  #chart-wrap {
    width: 100%; height: 340px; background: #0e1622;
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden; position: relative;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; margin-top: 10px;
  }
  .card-title { font-size: 11px; font-weight: 800; color: var(--blue); text-transform: uppercase; margin-bottom: 8px; letter-spacing: 0.5px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .pill { background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 7px 8px; font-size: 12px; }
  .pill small { display: block; color: var(--muted); font-size: 10px; margin-bottom: 2px; }
  .bull { color: var(--green); font-weight: 700; }
  .bear { color: var(--red); font-weight: 700; }
  .warn { color: var(--gold); font-weight: 700; }
  .zone-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 7px 8px; border-radius: 7px; background: var(--card2); margin-bottom: 6px; font-size: 12px; font-family: monospace;
  }
  .badge { padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 800; }
  .badge-major { background: rgba(255, 209, 102, 0.18); color: var(--gold); border: 1px solid var(--gold); }
  .badge-strong { background: rgba(56, 189, 248, 0.15); color: var(--blue); }
  .pos-card {
    background: var(--card2); border: 1px solid var(--border); border-radius: 9px;
    padding: 10px; margin-bottom: 8px; font-size: 12px;
  }
  .pos-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-weight: 800; }
  .pos-actions { display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }
  .pos-actions button { padding: 5px 8px; font-size: 11px; flex: 1; }
  .bottom-nav {
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 40;
    background: #0f1723; border-top: 1px solid var(--border);
    display: flex; justify-content: space-around; padding: 8px 4px;
  }
  .nav-btn {
    background: transparent; border: none; color: var(--muted);
    font-size: 12px; font-weight: 700; padding: 6px 12px; border-radius: 8px;
  }
  .nav-btn.active { background: #1b2a3e; color: var(--blue); }
  .modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.75);
    z-index: 50; align-items: center; justify-content: center; padding: 14px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: #131e2c; border: 1px solid #2e435e; border-radius: 12px;
    width: 100%; max-width: 390px; padding: 16px;
  }
  .field { margin-bottom: 10px; }
  .field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 700; }
  .field input, .field select { width: 100%; padding: 9px; background: #1a283b; color: #fff; border: 1px solid #324866; border-radius: 7px; font-size: 14px; }
  .opt-chip {
    display: inline-flex; align-items: center; gap: 4px;
    background: var(--card2); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 8px; font-size: 11px; font-weight: 700; cursor: pointer;
    user-select: none;
  }
  .opt-chip input { accent-color: var(--blue); cursor: pointer; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand-wrap">
    <svg class="logo-svg" width="26" height="26" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="AI Level Detector Logo">
      <rect x="1.5" y="1.5" width="29" height="29" rx="8" fill="#132236" stroke="#38bdf8" stroke-width="1.6"/>
      <line x1="9" y1="7" x2="9" y2="24" stroke="#18c28d" stroke-width="1.4" stroke-linecap="round"/>
      <rect x="6.5" y="11" width="5" height="8" rx="1.2" fill="#18c28d"/>
      <line x1="16" y1="8" x2="16" y2="25" stroke="#ff5c72" stroke-width="1.4" stroke-linecap="round"/>
      <rect x="13.5" y="12" width="5" height="8" rx="1.2" fill="#ff5c72"/>
      <circle cx="23" cy="10" r="3.2" fill="#ffd166" stroke="#0f1723" stroke-width="1.2"/>
      <path d="M6 25.5H26" stroke="#38bdf8" stroke-width="1.4" stroke-linecap="round" stroke-dasharray="2 2"/>
    </svg>
    <div class="brand">AI LEVEL DETECTOR <span>v4.38 WEB</span></div>
  </div>
  <div class="live-price" id="live-price">BTCUSDT: —</div>
</div>

<div class="banner" id="alert-banner">Loading live Binance market feed...</div>

<div class="controls">
  <select id="sym-select" onchange="loadMarket()">
    <option value="BTCUSDT">BTCUSDT</option>
    <option value="ETHUSDT">ETHUSDT</option>
    <option value="AVAXUSDT">AVAXUSDT</option>
    <option value="XAUUSDT">XAUUSDT</option>
  </select>
  <select id="tf-select" onchange="loadMarket()">
    <option value="1m">1m</option>
    <option value="5m">5m</option>
    <option value="15m">15m</option>
    <option value="1h" selected>1h</option>
    <option value="4h">4h</option>
    <option value="1d">1d</option>
  </select>
  <button class="btn-buy" onclick="openTradeModal('BUY')">+ BUY</button>
  <button class="btn-sell" onclick="openTradeModal('SELL')">+ SELL</button>
  <button id="auto-btn" class="btn-auto-on" onclick="toggleAuto()">Auto 15m: ON</button>
  <button onclick="loadMarket()">↻</button>
</div>

<div class="controls" id="layer-toolbar" style="border-top:1px solid #1e2d40; background:#0e1622; flex-wrap:wrap;">
  <label class="opt-chip"><input type="checkbox" id="chk-emas" checked onchange="applyLayerToggles()" /> EMAs</label>
  <label class="opt-chip"><input type="checkbox" id="chk-alert" checked onchange="applyLayerToggles()" /> Alert</label>
  <label class="opt-chip"><input type="checkbox" id="chk-liq" checked onchange="applyLayerToggles()" /> BSL/SSL</label>
  <label class="opt-chip"><input type="checkbox" id="chk-sr" checked onchange="applyLayerToggles()" /> S/R</label>
  <label class="opt-chip"><input type="checkbox" id="chk-ls" checked onchange="applyLayerToggles()" /> L/S</label>
  <label class="opt-chip"><input type="checkbox" id="chk-auto15" checked onchange="toggleAutoFromChk(this)" /> Auto 15m</label>
  <button onclick="resetChartView()">Reset</button>
  <button onclick="openReportModal()">Report</button>
  <button onclick="exportChartPng()">PNG</button>
</div>

<div class="section active" id="tab-chart">
  <div id="chart-wrap"></div>

  <div class="card">
    <div class="card-title">15m Rule-Based Trade Plan</div>
    <div id="plan-box" style="font-size:12px; line-height:1.5;">Loading...</div>
  </div>

  <div class="card">
    <div class="card-title">Nearest Resistance (Supply) & Support (Demand)</div>
    <div id="zones-box"></div>
  </div>
</div>

<div class="section" id="tab-analysis">
  <div class="card">
    <div class="card-title">Market Overview</div>
    <div class="grid-2" id="market-grid"></div>
  </div>

  <div class="card">
    <div class="card-title">Multi-Timeframe Bias</div>
    <div class="grid-3" id="mtf-grid"></div>
  </div>

  <div class="card">
    <div class="card-title">Liquidity Sweeps & Pools (BSL / SSL)</div>
    <div id="liq-box" style="font-size:12px; line-height:1.6;"></div>
  </div>
</div>

<div class="section" id="tab-paper">
  <div class="card">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
      <div class="card-title" style="margin:0;">Demo Futures Account</div>
      <button onclick="resetAccount()" style="padding:4px 8px; font-size:11px; color:#fca5a5;">Reset $100k</button>
    </div>
    <div class="grid-2" id="paper-metrics"></div>
  </div>

  <div class="card">
    <div class="card-title">Open Positions (<span id="pos-count">0</span>)</div>
    <div id="positions-list"></div>
  </div>

  <div class="card">
    <div class="card-title">Pending Limit Orders (<span id="ord-count">0</span>)</div>
    <div id="orders-list"></div>
  </div>

  <div class="card">
    <div class="card-title">Recent Closed Trades & Activity</div>
    <div id="history-list" style="font-size:11px; font-family:monospace; line-height:1.5;"></div>
  </div>
</div>

<div class="bottom-nav">
  <button class="nav-btn active" onclick="switchTab('chart', this)">📈 Chart & Zones</button>
  <button class="nav-btn" onclick="switchTab('analysis', this)">🧠 Analysis</button>
  <button class="nav-btn" onclick="switchTab('paper', this)">💼 Paper Trade</button>
</div>

<div class="modal-bg" id="trade-modal">
  <div class="modal">
    <h3 id="modal-title" style="margin-bottom:10px; font-size:15px;">Place Paper Order</h3>
    <div class="field">
      <label>Side</label>
      <select id="ord-side">
        <option value="BUY">BUY / LONG</option>
        <option value="SELL">SELL / SHORT</option>
      </select>
    </div>
    <div class="field">
      <label>Order Type</label>
      <select id="ord-type" onchange="document.getElementById('lim-wrap').style.display = this.value==='LIMIT'?'block':'none'">
        <option value="MARKET">MARKET</option>
        <option value="LIMIT">LIMIT</option>
      </select>
    </div>
    <div class="field" id="lim-wrap" style="display:none;">
      <label>Limit Price</label>
      <input type="number" step="any" id="ord-limit" />
    </div>
    <div class="grid-2">
      <div class="field">
        <label>Quantity (Units)</label>
        <input type="number" step="any" id="ord-qty" value="0.05" />
      </div>
      <div class="field">
        <label>Leverage (x)</label>
        <input type="number" id="ord-lev" value="20" min="1" max="125" />
      </div>
    </div>
    <div class="grid-2">
      <div class="field">
        <label>Take Profit (Optional)</label>
        <input type="number" step="any" id="ord-tp" placeholder="0" />
      </div>
      <div class="field">
        <label>Stop Loss (Optional)</label>
        <input type="number" step="any" id="ord-sl" placeholder="0" />
      </div>
    </div>
    <div style="display:flex; gap:8px; margin-top:12px;">
      <button onclick="closeModal()" style="flex:1;">Cancel</button>
      <button class="btn-buy" id="submit-ord-btn" onclick="submitOrder()" style="flex:2;">Submit Order</button>
    </div>
  </div>
</div>

<div class="modal-bg" id="report-modal">
  <div class="modal" style="max-width:440px;">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <h3 style="font-size:15px;">Market & Paper Report</h3>
      <button onclick="closeReportModal()" style="padding:4px 8px;">✕</button>
    </div>
    <pre id="report-pre" style="background:#0b111a; border:1px solid #25364d; border-radius:8px; padding:10px; font-size:11px; max-height:320px; overflow:auto; white-space:pre-wrap;"></pre>
    <div style="display:flex; gap:8px; margin-top:10px;">
      <button onclick="copyReportText()" style="flex:1;">Copy</button>
      <button class="btn-buy" onclick="downloadReportJson()" style="flex:1;">Download JSON</button>
    </div>
  </div>
</div>

<script>
let chart, candleSeries, ema20Series, ema50Series;
let priceLines = [];
let liqLines = [];
let lsLines = [];
let latestData = null;
let lastReportObj = null;

function initChart() {
  const container = document.getElementById('chart-wrap');
  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: 340,
    layout: { background: { color: '#0e1622' }, textColor: '#9fb2c7' },
    grid: { vertLines: { color: '#192638' }, horzLines: { color: '#192638' } },
    timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#25364d' },
    rightPriceScale: { borderColor: '#25364d' },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: '#18c28d', downColor: '#ff5c72',
    borderUpColor: '#18c28d', borderDownColor: '#ff5c72',
    wickUpColor: '#18c28d', wickDownColor: '#ff5c72',
  });
  ema20Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, title: 'EMA20' });
  ema50Series = chart.addLineSeries({ color: '#ffb74d', lineWidth: 1.5, title: 'EMA50' });

  window.addEventListener('resize', () => {
    chart.applyOptions({ width: container.clientWidth });
  });
}

function fmt(v) {
  if (v === null || v === undefined || isNaN(v)) return '—';
  v = Number(v);
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  if (Math.abs(v) >= 10) return v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return v.toLocaleString(undefined, { minimumFractionDigits: 4, maximumFractionDigits: 4 });
}

function switchTab(name, el) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  el.classList.add('active');
}

async function loadMarket() {
  const sym = document.getElementById('sym-select').value;
  const tf = document.getElementById('tf-select').value;
  try {
    const res = await fetch(`/api/market?symbol=${sym}&tf=${tf}`);
    const data = await res.json();
    latestData = data;
    renderAll(data);
  } catch (e) {
    document.getElementById('alert-banner').innerText = 'Connection error: ' + e.message;
  }
}

function renderAll(d) {
  document.getElementById('live-price').innerText = `${d.symbol}: ${fmt(d.snapshot.price)}`;
  document.getElementById('alert-banner').innerText = `[${d.updated_at}] ${d.banner}`;

  const autoBtn = document.getElementById('auto-btn');
  const autoOn = d.paper.auto_trade_enabled;
  autoBtn.innerText = `Auto 15m: ${autoOn ? 'ON' : 'OFF'}`;
  autoBtn.className = autoOn ? 'btn-auto-on' : '';
  const chkAuto = document.getElementById('chk-auto15');
  if (chkAuto) chkAuto.checked = Boolean(autoOn);

  candleSeries.setData(d.candles);
  ema20Series.setData(d.ema20_line);
  ema50Series.setData(d.ema50_line);

  applyLayerToggles();

  const p = d.plan_15m;
  const sideCls = p.side.includes('LONG') ? 'bull' : (p.side.includes('SHORT') ? 'bear' : 'warn');
  let planHtml = `<div class="${sideCls}" style="font-size:13px;">${p.side} • ${p.status}</div>`;
  if (p.entry) planHtml += `<div>Trigger Zone: <b>${fmt(p.entry[0])} – ${fmt(p.entry[1])}</b></div>`;
  if (p.sl) planHtml += `<div class="bear">Stop Loss: ${fmt(p.sl)}</div>`;
  if (p.tps && p.tps.length) planHtml += `<div class="bull">Targets: ${p.tps.slice(0,3).map(fmt).join(' / ')}</div>`;
  if (d.ls_lines) {
    if (d.ls_lines.long) planHtml += `<div class="bull">Planned LONG Line: <b>${fmt(d.ls_lines.long.price)}</b> (${d.ls_lines.long.source})</div>`;
    if (d.ls_lines.short) planHtml += `<div class="bear">Planned SHORT Line: <b>${fmt(d.ls_lines.short.price)}</b> (${d.ls_lines.short.source})</div>`;
  }
  planHtml += `<div style="color:var(--muted); margin-top:4px;">${p.note}</div>`;
  document.getElementById('plan-box').innerHTML = planHtml;

  let zHtml = '';
  (d.resistances || []).slice().reverse().forEach(z => {
    const dist = ((z.mid / d.snapshot.price) - 1) * 100;
    zHtml += `<div class="zone-row">
      <span class="bear">RES ${fmt(z.low)}–${fmt(z.high)}</span>
      <span>${dist >= 0 ? '+' : ''}${dist.toFixed(2)}%</span>
      <span class="badge ${z.grade==='MAJOR'?'badge-major':'badge-strong'}">${z.grade} ${z.tf_label}</span>
    </div>`;
  });
  (d.supports || []).forEach(z => {
    const dist = ((z.mid / d.snapshot.price) - 1) * 100;
    zHtml += `<div class="zone-row">
      <span class="bull">SUP ${fmt(z.low)}–${fmt(z.high)}</span>
      <span>${dist >= 0 ? '+' : ''}${dist.toFixed(2)}%</span>
      <span class="badge ${z.grade==='MAJOR'?'badge-major':'badge-strong'}">${z.grade} ${z.tf_label}</span>
    </div>`;
  });
  document.getElementById('zones-box').innerHTML = zHtml || '<div style="color:var(--muted)">No nearby zones</div>';

  const bCls = d.bias === 'BULLISH' ? 'bull' : (d.bias === 'BEARISH' ? 'bear' : 'warn');
  document.getElementById('market-grid').innerHTML = `
    <div class="pill"><small>Bias (${d.tf})</small><span class="${bCls}">${d.bias}</span></div>
    <div class="pill"><small>Structure</small><b>${d.structure}</b></div>
    <div class="pill"><small>EMA 20 / 50</small><b>${fmt(d.ema20)} / ${fmt(d.ema50)}</b></div>
    <div class="pill"><small>ATR (14) / Funding</small><b>${fmt(d.atr)} / ${(d.snapshot.funding*100).toFixed(4)}%</b></div>
  `;

  let mtfHtml = '';
  Object.entries(d.mtf_bias).forEach(([k, v]) => {
    const c = v === 'BULLISH' ? 'bull' : (v === 'BEARISH' ? 'bear' : 'warn');
    mtfHtml += `<div class="pill"><small>${k.toUpperCase()}</small><span class="${c}">${v.split(' ')[0]}</span></div>`;
  });
  document.getElementById('mtf-grid').innerHTML = mtfHtml;

  let liqHtml = `<div>High Sweep: <b>${d.sweep_high ? 'ACTIVE' : 'None'}</b> | Low Sweep: <b>${d.sweep_low ? 'ACTIVE' : 'None'}</b></div>`;
  (d.bsl || []).forEach(b => liqHtml += `<div class="bear">BSL Pool: ${fmt(b.mid)} (${b.touches} touches)</div>`);
  (d.ssl || []).forEach(s => liqHtml += `<div class="bull">SSL Pool: ${fmt(s.mid)} (${s.touches} touches)</div>`);
  document.getElementById('liq-box').innerHTML = liqHtml;

  renderPaper(d.paper);
}

function renderPaper(p) {
  const uCls = p.unrealized_pnl >= 0 ? 'bull' : 'bear';
  const rCls = p.realized_pnl >= 0 ? 'bull' : 'bear';
  document.getElementById('paper-metrics').innerHTML = `
    <div class="pill"><small>Equity (USD)</small><b>$${p.equity.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</b></div>
    <div class="pill"><small>Available Funds</small><b>$${p.available_funds.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</b></div>
    <div class="pill"><small>Unrealized PnL</small><span class="${uCls}">${p.unrealized_pnl >= 0 ? '+' : ''}${p.unrealized_pnl.toFixed(2)}</span></div>
    <div class="pill"><small>Realized PnL</small><span class="${rCls}">${p.realized_pnl >= 0 ? '+' : ''}${p.realized_pnl.toFixed(2)}</span></div>
  `;

  document.getElementById('pos-count').innerText = p.positions.length;
  let posHtml = '';
  p.positions.forEach(pos => {
    const sCls = pos.side === 'BUY' ? 'bull' : 'bear';
    const pnlCls = pos.upnl >= 0 ? 'bull' : 'bear';
    posHtml += `<div class="pos-card">
      <div class="pos-head">
        <span>${pos.symbol} <span class="${sCls}">${pos.side === 'BUY' ? 'LONG' : 'SHORT'} ${pos.leverage}x</span></span>
        <span class="${pnlCls}">${pos.upnl >= 0 ? '+' : ''}${pos.upnl.toFixed(2)} (${pos.upnl_pct.toFixed(1)}%)</span>
      </div>
      <div class="grid-2" style="font-size:11px; color:var(--muted);">
        <div>Qty: <b style="color:#fff">${Number(pos.qty).toFixed(4)}</b></div>
        <div>Entry: <b style="color:#fff">${fmt(pos.entry_price)}</b></div>
        <div>Last: <b style="color:#fff">${fmt(pos.last_price)}</b></div>
        <div>Liq: <b class="bear">${fmt(pos.liq_price)}</b></div>
        <div>TP: <b class="bull">${fmt(pos.tp)}</b></div>
        <div>SL: <b class="bear">${fmt(pos.sl)}</b></div>
      </div>
      <div class="pos-actions">
        <button onclick="editTpSl('${pos.id}', ${pos.tp || 0}, ${pos.sl || 0})">✎ TP/SL</button>
        <button onclick="addQty('${pos.id}')">+ Qty</button>
        <button onclick="addMargin('${pos.id}')">+ Margin</button>
        <button class="btn-sell" onclick="closePos('${pos.id}')">Close</button>
      </div>
    </div>`;
  });
  document.getElementById('positions-list').innerHTML = posHtml || '<div style="color:var(--muted); font-size:12px;">No open positions</div>';

  document.getElementById('ord-count').innerText = p.pending_orders.length;
  let ordHtml = '';
  p.pending_orders.forEach(o => {
    ordHtml += `<div class="zone-row">
      <span>${o.symbol} ${o.side} ${o.qty} @ ${fmt(o.limit_price)}</span>
      <button class="btn-sell" style="padding:3px 7px;" onclick="cancelOrder('${o.id}')">Cancel</button>
    </div>`;
  });
  document.getElementById('orders-list').innerHTML = ordHtml || '<div style="color:var(--muted); font-size:12px;">No pending limit orders</div>';

  let hHtml = '';
  (p.history || []).slice(0, 8).forEach(h => {
    const c = h.pnl >= 0 ? 'bull' : 'bear';
    hHtml += `<div>[${h.closed_at}] ${h.symbol} ${h.side} | <span class="${c}">${h.pnl >= 0 ? '+' : ''}${h.pnl.toFixed(2)}</span> (${h.reason})</div>`;
  });
  (p.activity_log || []).slice(0, 6).forEach(a => {
    hHtml += `<div style="color:var(--muted)">[${a.time}] ${a.message}</div>`;
  });
  document.getElementById('history-list').innerHTML = hHtml || 'No history yet';
}

function openTradeModal(side) {
  const sym = document.getElementById('sym-select').value;
  document.getElementById('modal-title').innerText = `Paper Order — ${sym}`;
  document.getElementById('ord-side').value = side;
  document.getElementById('ord-qty').value = (sym === 'BTCUSDT' || sym === 'XAUUSDT') ? '0.05' : '5';
  if (latestData) {
    document.getElementById('ord-limit').value = latestData.snapshot.price;
  }
  document.getElementById('trade-modal').classList.add('open');
}
function closeModal() { document.getElementById('trade-modal').classList.remove('open'); }

async function submitOrder() {
  const payload = {
    symbol: document.getElementById('sym-select').value,
    side: document.getElementById('ord-side').value,
    order_type: document.getElementById('ord-type').value,
    qty: parseFloat(document.getElementById('ord-qty').value),
    leverage: parseInt(document.getElementById('ord-lev').value),
    limit_price: parseFloat(document.getElementById('ord-limit').value) || null,
    tp: parseFloat(document.getElementById('ord-tp').value) || null,
    sl: parseFloat(document.getElementById('ord-sl').value) || null,
  };
  const res = await fetch('/api/paper/order', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  });
  const out = await res.json();
  if (!res.ok) { alert(out.detail || 'Order failed'); return; }
  closeModal();
  renderPaper(out.paper);
}

async function closePos(id) {
  const res = await fetch(`/api/paper/position/${id}/close`, { method: 'POST' });
  const out = await res.json();
  if (res.ok) renderPaper(out.paper);
}

async function editTpSl(id, curTp, curSl) {
  const tp = prompt('Enter Take Profit (0 to clear):', curTp || '');
  if (tp === null) return;
  const sl = prompt('Enter Stop Loss (0 to clear):', curSl || '');
  if (sl === null) return;
  const res = await fetch(`/api/paper/position/${id}/tpsl`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tp: parseFloat(tp) || null, sl: parseFloat(sl) || null })
  });
  const out = await res.json();
  if (res.ok) renderPaper(out.paper);
}

async function addQty(id) {
  const q = prompt('Enter additional quantity to add:');
  if (!q) return;
  const res = await fetch(`/api/paper/position/${id}/add_qty`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ qty: parseFloat(q) })
  });
  const out = await res.json();
  if (!res.ok) alert(out.detail || 'Failed');
  else renderPaper(out.paper);
}

async function addMargin(id) {
  const m = prompt('Enter extra margin ($) to add:');
  if (!m) return;
  const res = await fetch(`/api/paper/position/${id}/add_margin`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ margin: parseFloat(m) })
  });
  const out = await res.json();
  if (!res.ok) alert(out.detail || 'Failed');
  else renderPaper(out.paper);
}

async function cancelOrder(id) {
  const res = await fetch(`/api/paper/order/${id}/cancel`, { method: 'POST' });
  const out = await res.json();
  if (res.ok) renderPaper(out.paper);
}

async function toggleAuto() {
  const res = await fetch('/api/paper/toggle_auto', { method: 'POST' });
  const out = await res.json();
  if (res.ok) renderPaper(out.paper);
}

async function resetAccount() {
  if (!confirm('Reset demo balance back to $100,000?')) return;
  const res = await fetch('/api/paper/reset', { method: 'POST' });
  const out = await res.json();
  if (res.ok) renderPaper(out.paper);
}

function toggleAutoFromChk(el) {
  if (!latestData || Boolean(latestData.paper.auto_trade_enabled) !== el.checked) {
    toggleAuto();
  }
}

function applyLayerToggles() {
  if (!latestData) return;
  const showEmas = document.getElementById('chk-emas')?.checked ?? true;
  const showAlert = document.getElementById('chk-alert')?.checked ?? true;
  const showLiq = document.getElementById('chk-liq')?.checked ?? true;
  const showSr = document.getElementById('chk-sr')?.checked ?? true;
  const showLs = document.getElementById('chk-ls')?.checked ?? true;

  document.getElementById('alert-banner').style.display = showAlert ? 'block' : 'none';
  ema20Series.applyOptions({ visible: showEmas });
  ema50Series.applyOptions({ visible: showEmas });

  priceLines.forEach(pl => candleSeries.removePriceLine(pl));
  priceLines = [];
  liqLines.forEach(pl => candleSeries.removePriceLine(pl));
  liqLines = [];
  lsLines.forEach(pl => candleSeries.removePriceLine(pl));
  lsLines = [];

  if (showSr) {
    (latestData.resistances || []).forEach(z => {
      priceLines.push(candleSeries.createPriceLine({
        price: z.mid, color: '#ff5c72', lineWidth: 1, lineStyle: 2,
        axisLabelVisible: true, title: `R ${z.grade} (${z.tf_label})`
      }));
    });
    (latestData.supports || []).forEach(z => {
      priceLines.push(candleSeries.createPriceLine({
        price: z.mid, color: '#18c28d', lineWidth: 1, lineStyle: 2,
        axisLabelVisible: true, title: `S ${z.grade} (${z.tf_label})`
      }));
    });
  }

  if (showLiq) {
    (latestData.bsl || []).forEach(b => {
      liqLines.push(candleSeries.createPriceLine({
        price: b.mid, color: '#a855f7', lineWidth: 1, lineStyle: 3,
        axisLabelVisible: true, title: `BSL (${b.touches})`
      }));
    });
    (latestData.ssl || []).forEach(s => {
      liqLines.push(candleSeries.createPriceLine({
        price: s.mid, color: '#22d3ee', lineWidth: 1, lineStyle: 3,
        axisLabelVisible: true, title: `SSL (${s.touches})`
      }));
    });
  }

  if (showLs && latestData.ls_lines) {
    if (latestData.ls_lines.long && Number.isFinite(Number(latestData.ls_lines.long.price))) {
      lsLines.push(candleSeries.createPriceLine({
        price: Number(latestData.ls_lines.long.price),
        color: '#18c28d',
        lineWidth: 2,
        lineStyle: 0,
        axisLabelVisible: true,
        title: latestData.ls_lines.long.label || 'LONG PLAN'
      }));
    }
    if (latestData.ls_lines.short && Number.isFinite(Number(latestData.ls_lines.short.price))) {
      lsLines.push(candleSeries.createPriceLine({
        price: Number(latestData.ls_lines.short.price),
        color: '#ff5c72',
        lineWidth: 2,
        lineStyle: 0,
        axisLabelVisible: true,
        title: latestData.ls_lines.short.label || 'SHORT PLAN'
      }));
    }
  }
}

function resetChartView() {
  if (chart && chart.timeScale) {
    chart.timeScale().resetTimeScale();
  }
  loadMarket();
}

function exportChartPng() {
  if (!chart || typeof chart.takeScreenshot !== 'function') {
    alert('Screenshot not supported in this browser.');
    return;
  }
  const canvas = chart.takeScreenshot();
  const link = document.createElement('a');
  const sym = document.getElementById('sym-select').value;
  const tf = document.getElementById('tf-select').value;
  link.download = `${sym}_${tf}_chart.png`;
  link.href = canvas.toDataURL('image/png');
  link.click();
}

async function openReportModal() {
  const sym = document.getElementById('sym-select').value;
  const tf = document.getElementById('tf-select').value;
  document.getElementById('report-pre').innerText = 'Generating report...';
  document.getElementById('report-modal').classList.add('open');
  try {
    const res = await fetch(`/api/report?symbol=${sym}&tf=${tf}`);
    const data = await res.json();
    lastReportObj = data;
    document.getElementById('report-pre').innerText = JSON.stringify(data, null, 2);
  } catch (e) {
    document.getElementById('report-pre').innerText = 'Error: ' + e.message;
  }
}

function closeReportModal() {
  document.getElementById('report-modal').classList.remove('open');
}

function copyReportText() {
  const txt = document.getElementById('report-pre').innerText;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(() => alert('Report copied'));
  }
}

function downloadReportJson() {
  if (!lastReportObj) return;
  const blob = new Blob([JSON.stringify(lastReportObj, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${lastReportObj.symbol}_${lastReportObj.tf}_report.json`;
  a.click();
}

initChart();
loadMarket();
setInterval(loadMarket, 20000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE