"""Round 5 TDD regression tests for verified parity, buying-power, and exit/backtest bugs.

1. modules/backtest.apply_w52_position vs core/indicators._positive_bars:
   Rows where high > 0 and low <= 0 (or low > 0 and high <= 0) must be excluded from both
   52-week high/low and positive-bar count, matching live _positive_bars semantics.
2. api/orders.get_deposit_balance:
   Explicit zero nrcvb_buy_amt (or ord_psbl_amt) must also keep d2_deposit == 0 instead of
   falling back to d2_real (which live auto-trade buying.py reads as avail_cash).
3. modules/exit_rules.evaluate_exit & modules/portfolio_backtest:
   Omitted or zero roll_high_5 / roll_high_10 must NOT falsely grant time-stop grace via
   0.0 >= 0.0.
4. modules/portfolio_backtest.run_portfolio (rotation):
   - Rotation must not liquidate a position when daily_loss_limit halts new buys.
   - Rotation must release the sold position's risk back into heat_budget so the
     replacement entry is not blocked by stale heat.
5. modules/portfolio_backtest.run_portfolio (_intraday_stop_level / _price_exit_confirmed):
   Custom ts_act_fn must take precedence over TS_ACTIVATION_MODE='breakeven' in intraday
   exits and portfolio heat, matching the close-price exit path.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import api
import config
from api import orders as api_orders
from core import indicators
from modules import backtest as bt
from modules import exit_rules as xr
from modules import portfolio_backtest as pbt


# =========================================================================
# 1. apply_w52_position vs core.indicators._positive_bars parity
# =========================================================================

def test_apply_w52_position_excludes_partial_zero_high_positive_low_zero_bar():
    """Round 4 finding: a bar with high>0 and low==0 must not pollute 52w high."""
    n = 260
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y%m%d")
    df = pd.DataFrame({
        "date": dates,
        "high": np.full(n, 111.2, dtype=float),
        "low": np.full(n, 90.0, dtype=float),
        "close": np.full(n, 105.0, dtype=float),
    })
    # Malformed / partial-zero bar inside the 52-week window: high > 0, low == 0
    df.loc[n - 20, "high"] = 234.9
    df.loc[n - 20, "low"] = 0.0

    bt.apply_w52_position(df)
    now = datetime.strptime(df["date"].iloc[-1], "%Y%m%d")
    live_h, live_l = indicators.w52_band(df, now=now)
    live_pos = indicators.w52_position(df, float(df["close"].iloc[-1]), now=now)

    assert live_h == pytest.approx(111.2, rel=1e-12)
    assert float(df["roll_high_52w"].iloc[-1]) == pytest.approx(live_h, rel=1e-12), (
        f"backtest included high>0 & low==0 bar: {df['roll_high_52w'].iloc[-1]} vs live {live_h}"
    )
    assert float(df["roll_low_52w"].iloc[-1]) == pytest.approx(live_l, rel=1e-12)
    assert float(df["w52_pos"].iloc[-1]) == pytest.approx(live_pos, rel=1e-12)


def test_apply_w52_position_excludes_partial_zero_low_positive_high_zero_bar_and_count():
    """Symmetric case: high==0 & low>0 must not pollute 52w low or inflate positive bar count."""
    # 199 valid bars inside 365D + 2 malformed (high=0, low=50) bars inside 365D,
    # plus 20 earlier valid bars outside 365D with high=300.
    # Live _positive_bars sees only 199 valid bars in 365D (< 200) and falls back to all history (high=300, low=90).
    dates = pd.bdate_range("2023-06-01", periods=360).strftime("%Y%m%d")
    df = pd.DataFrame({
        "date": dates,
        "high": np.full(len(dates), 120.0, dtype=float),
        "low": np.full(len(dates), 90.0, dtype=float),
        "close": np.full(len(dates), 110.0, dtype=float),
    })
    # Earlier bar outside the last 365 calendar days sets historical high = 300
    df.loc[0, "high"] = 300.0
    now = datetime.strptime(df["date"].iloc[-1], "%Y%m%d")
    cutoff = (now - pd.Timedelta(days=365)).strftime("%Y%m%d")
    in_win_idx = df.index[df["date"] >= cutoff].tolist()
    # Keep exactly 199 valid bars in-window; make the rest high=0, low=50 (partial zero)
    for idx in in_win_idx[:-199]:
        df.loc[idx, "high"] = 0.0
        df.loc[idx, "low"] = 50.0

    bt.apply_w52_position(df)
    live_h, live_l = indicators.w52_band(df, now=now)
    live_pos = indicators.w52_position(df, float(df["close"].iloc[-1]), now=now)

    assert live_h == pytest.approx(300.0, rel=1e-12)
    assert live_l == pytest.approx(90.0, rel=1e-12)
    assert float(df["roll_high_52w"].iloc[-1]) == pytest.approx(live_h, rel=1e-12)
    assert float(df["roll_low_52w"].iloc[-1]) == pytest.approx(live_l, rel=1e-12)
    assert float(df["w52_pos"].iloc[-1]) == pytest.approx(live_pos, rel=1e-12)


# =========================================================================
# 2. api/orders.get_deposit_balance: explicit zero nrcvb_buy_amt -> d2_deposit == 0
# =========================================================================

def test_get_deposit_balance_explicit_zero_nrcvb_does_not_leak_d2_real_to_d2_deposit(monkeypatch):
    """When nrcvb_buy_amt='0', d2_deposit (used by auto-trade buying.py) must also stay 0."""
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(api_orders, "get_deposit", lambda *a, **k: {
        "rt_cd": "0",
        "output": {"nrcvb_buy_amt": "0", "ord_psbl_amt": "9000000", "ord_psbl_cash": "0"},
    })
    monkeypatch.setattr(api, "get_domestic_balance", lambda *a, **k: (
        [], [{"dnca_tot_amt": "3000000", "prvs_rcdl_excc_amt": "3000000"}],
    ))
    monkeypatch.setattr(api_orders, "get_foreign_deposit", lambda *a, **k: {"rt_cd": "1"})

    res = api_orders.get_deposit_balance("11111111", "01")
    assert res["order_possible"] == 0
    assert res["d2_deposit"] == 0, (
        f"explicit nrcvb_buy_amt='0' leaked d2_real({res['d2_real']:,}) into d2_deposit: {res}"
    )


# =========================================================================
# 3. exit_rules & portfolio_backtest: missing/zero roll_high_5/10 must not grace time-stop
# =========================================================================

def test_time_stop_not_graced_when_rolling_highs_missing_or_zero():
    """Omitted roll_high_5/10 in decide_sell or zero halt-bar highs must trigger TIME_STOP."""
    cfg = {
        "use_atr": False,
        "use_time_stop": True,
        "time_stop_days": 15,
        "time_stop_min": 0.0,
        "ts_act": 10.0,
        "ts_callback": 5.0,
        "ts_atr_mult": 3.5,
        "ts_breakeven": False,
        "sell_score_limit": 4.0,
    }
    # Omitting roll_high_5/roll_high_10 in decide_sell previously defaulted to 0.0 >= 0.0 -> graced!
    sell, reason = pbt.decide_sell(
        price=99.0, high=101.0, avg=100.0, sl_rate=-10.0, atr_applied=False, is_bep=False,
        holding_days=20, state="상승", state_reason="", raw_score=7.0, sell_check=7.0,
        ema60=95.0, atr=0.0, cfg=cfg,
    )
    assert sell and reason == "시간청산", f"missing roll_high_5/10 falsely graced time-stop: {(sell, reason)}"

    # Explicit 0.0 (e.g. halt bars) in evaluate_exit must also not count as upward momentum
    rules = xr.ExitRules(use_atr=False, use_time_stop=True, time_stop_days=15, time_stop_min=0.0,
                         ts_breakeven=False, sell_score_limit=4.0)
    inp = xr.ExitInputs(
        price=99.0, avg=100.0, high=101.0, profit_rate=-1.0, holding_days=20,
        sl_rate=-10.0, state="상승", score=7.0, ema60=95.0,
        roll_high_5=0.0, roll_high_10=0.0,
    )
    dec = xr.evaluate_exit(inp, rules)
    assert dec.sell and dec.code == xr.TIME_STOP, f"zero roll_high_5/10 falsely graced time-stop: {dec}"


# =========================================================================
# 4. portfolio_backtest rotation: daily_loss_limit halt & heat_budget release
# =========================================================================

def _make_simple_df(dates, close_vals, atr_val=100.0, rsi_val=55.0):
    c = np.asarray(close_vals, dtype=float)
    return pd.DataFrame({
        "date": list(dates),
        "open": c,
        "high": c * 1.01,
        "low": c * 0.99,
        "close": c,
        "EMA60": c * 0.9,
        "ATR": np.full(len(dates), atr_val, dtype=float),
        "RSI": np.full(len(dates), rsi_val, dtype=float),
        "w52_pos": np.full(len(dates), 70.0, dtype=float),
        "roll_high_5": c * 1.01,
        "roll_high_10": c * 1.01,
    })


def test_rotation_does_not_liquidate_when_halted_by_daily_loss_limit(monkeypatch):
    """When daily_loss_limit halts new buys, rotation must NOT sell the existing holding."""
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setitem(config.SELL_STRATEGY, "USE_ATR_STOP", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "STOP_LOSS_RATE", -30.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TIME_STOP_USE", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "SELL_SCORE", 1.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "BUY_SCORE", 6.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "TREND_QUALITY_MAX", 0.0)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 100.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_VOLATILITY_TARGET", 0.0, raising=False)

    dates = ["20250102", "20250103", "20250106"]
    # A bought on day 0 at 10000, drops 10% on day 1 (triggers daily_loss_limit=5%)
    # B becomes a strong candidate (score 9.0 vs A score 5.0) on day 1
    dfs = {
        "A": _make_simple_df(dates, [10000.0, 9000.0, 9100.0]),
        "B": _make_simple_df(dates, [10000.0, 10000.0, 10000.0]),
    }
    status = {
        "A": {
            "20250102": (8.0, 8.0, True, "매수", ""),
            "20250103": (5.0, 5.0, True, "상승", ""),
            "20250106": (5.0, 5.0, True, "상승", ""),
        },
        "B": {
            "20250102": (3.0, 3.0, False, "관망", ""),
            "20250103": (9.0, 9.0, True, "매수", ""),
            "20250106": (3.0, 3.0, False, "관망", ""),
        },
    }

    res = pbt.run_portfolio(
        dfs, status, dates, initial_capital=10_000_000, slots=1, invest_ratio=1.0,
        heat_cap_pct=0.0, rank_fn="legacy", daily_loss_limit=5.0,
        rotation={"margin": 2.0},
    )
    rot_trades = [t for t in res["trades"] if t["reason"] == "교체"]
    assert res["rotations"] == 0 and not rot_trades, (
        f"rotation liquidated holding on a daily_loss_limit halted day: {res['trades']}"
    )


def test_rotation_releases_heat_budget_for_replacement_buy(monkeypatch):
    """Selling weakest via rotation must release its risk back into heat_budget for the new buy."""
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setitem(config.SELL_STRATEGY, "USE_ATR_STOP", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "STOP_LOSS_RATE", -10.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TIME_STOP_USE", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "SELL_SCORE", 1.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "BUY_SCORE", 6.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "TREND_QUALITY_MAX", 0.0)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 10.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_VOLATILITY_TARGET", 0.0, raising=False)

    dates = ["20250102", "20250103"]
    dfs = {
        "A": _make_simple_df(dates, [100000.0, 100000.0], atr_val=0.0),
        "B": _make_simple_df(dates, [100000.0, 100000.0], atr_val=0.0),
    }
    status = {
        "A": {
            "20250102": (8.0, 8.0, True, "매수", ""),
            "20250103": (5.0, 5.0, True, "상승", ""),
        },
        "B": {
            "20250102": (3.0, 3.0, False, "관망", ""),
            "20250103": (9.0, 9.0, True, "매수", ""),
        },
    }

    # heat_cap_pct=10% with STOP_LOSS_RATE=-10% and invest_ratio=1.0 -> A consumes ~100% of heat_budget!
    # On day 1, rotation sells A and should immediately buy B using the released heat budget.
    res = pbt.run_portfolio(
        dfs, status, dates, initial_capital=10_000_000, slots=1, invest_ratio=1.0,
        heat_cap_pct=10.0, rank_fn="legacy", rotation={"margin": 2.0},
    )
    assert res["rotations"] == 1
    b_buys = [t for t in res["trades"] if t["code"] == "B" and t["reason"] == "매수"]
    assert len(b_buys) == 1 and res["heat_capped_buys"] == 0, (
        f"replacement buy for B was blocked/capped by stale heat_budget after rotating out A: "
        f"heat_capped_buys={res['heat_capped_buys']}, trades={res['trades']}"
    )


# =========================================================================
# 5. portfolio_backtest: ts_act_fn honored in intraday stop level when TS_ACTIVATION_MODE=breakeven
# =========================================================================

def test_intraday_exit_honors_ts_act_fn_under_breakeven_mode(monkeypatch):
    """When ts_act_fn is supplied under TS_ACTIVATION_MODE='breakeven', intraday TS must use ts_act_fn."""
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setitem(config.SELL_STRATEGY, "USE_ATR_STOP", True)
    monkeypatch.setitem(config.SELL_STRATEGY, "ATR_STOP_MULTIPLIER", 2.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "STOP_LOSS_RATE", -20.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TS_ACTIVATION_MODE", "breakeven")
    monkeypatch.setitem(config.SELL_STRATEGY, "TS_ACTIVATION_ATR_MULTIPLIER", 3.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TS_ACTIVATION_MAX_RATE", 0.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TRAILING_STOP_CALLBACK_RATE", 5.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TRAILING_ATR_MULTIPLIER", 1.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TIME_STOP_USE", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "SELL_SCORE", 1.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "BUY_SCORE", 6.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "TREND_QUALITY_MAX", 0.0)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 100.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_VOLATILITY_TARGET", 0.0, raising=False)

    # Buy at 10000 with ATR=1000:
    # - breakeven_activation_rate = cb/(100-cb)*100 with cb = 1000*3/10000*100 = 30% -> 42.86%
    # - custom ts_act_fn = 5.0%
    # Day 1 high = 12000 (MFE = +20%: >= 5% custom ts_act_fn, < 42.86% breakeven!)
    # Day 2 low = 10500 (drop from 12000 = 12.5% >= callback max(5%, 1000/12000=8.33%)), close = 11900 (so close does NOT trigger TS)
    dates = ["20250102", "20250103", "20250106"]
    df = pd.DataFrame({
        "date": dates,
        "open": [10000.0, 11000.0, 11800.0],
        "high": [10000.0, 12000.0, 11900.0],
        "low": [10000.0, 11000.0, 10500.0],
        "close": [10000.0, 11800.0, 11900.0],
        "EMA60": [9000.0, 9000.0, 9000.0],
        "ATR": [1000.0, 1000.0, 1000.0],
        "RSI": [55.0, 55.0, 55.0],
        "w52_pos": [70.0, 70.0, 70.0],
        "roll_high_5": [10000.0, 12000.0, 12000.0],
        "roll_high_10": [10000.0, 12000.0, 12000.0],
    })
    status = {
        "A": {
            "20250102": (8.0, 8.0, True, "매수", ""),
            "20250103": (8.0, 8.0, True, "매수", ""),
            "20250106": (8.0, 8.0, True, "매수", ""),
        }
    }

    res = pbt.run_portfolio(
        {"A": df}, status, dates, initial_capital=10_000_000, slots=1, invest_ratio=1.0,
        heat_cap_pct=0.0, rank_fn="legacy", exit_intraday=True,
        ts_act_fn=lambda atr, avg: 5.0,
    )
    ts_sells = [t for t in res["sells"] if t["reason"] == "트레일링스탑"]
    assert len(ts_sells) == 1, (
        f"exit_intraday ignored custom ts_act_fn under TS_ACTIVATION_MODE='breakeven': {res['trades']}"
    )
    assert res["intraday_mismatch"] == 0, (
        f"_price_exit_confirmed disagreed with _intraday_stop_level: mismatch={res['intraday_mismatch']}"
    )
