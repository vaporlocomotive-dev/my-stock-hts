"""Round 6 TDD regression tests for verified account masking and ETF parity bugs.

1. modules/account.py:sync_today_trades per-item exception appends raw cano-acnt to
   failed_accounts (printed directly to console) instead of _mask_account(cano)-acnt.
2. modules/account.py:sync_today_trades external domestic ETF sell omits is_etf in
   trading_cost.realized_profit, overcharging SELL_TAX_RATE.
3. modules/backtest.py: run_monte_carlo_simulation, run_walk_forward, and run_backtest
   do not propagate is_etf to simulate_strategy.
4. modules/backtest.py:simulate_strategy & modules/portfolio_backtest.py:run_portfolio
   omit is_etf in utils.adjust_to_tick, rounding domestic ETF fills to stock ticks
   instead of the 5-KRW ETF tick grid.
5. modules/backtest.py:simulate_strategy skips `prev_row = row` when buy_price <= 0
   triggers `continue`.
"""
import ast
from unittest.mock import patch

import pandas as pd
import pytest

import api
import config
from core import trading_cost, utils
from modules import account, backtest, db_manager
from modules import portfolio_backtest as pbt
from modules.auto_trade import conclusion as concl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_daily_df(dates, price=40000.0):
    n = len(dates)
    return pd.DataFrame({
        "date": list(dates),
        "open": [price] * n,
        "high": [price] * n,
        "low": [price] * n,
        "close": [price] * n,
        "volume": [100_000.0] * n,
        "EMA5": [price] * n,
        "EMA20": [price] * n,
        "EMA60": [price * 0.9] * n,
        "EMA120": [price * 0.85] * n,
        "RSI": [55.0] * n,
        "ADX": [25.0] * n,
        "CCI": [50.0] * n,
        "ATR": [400.0] * n,
        "OBV": [1000.0] * n,
        "OBV_MA": [900.0] * n,
        "SAR": [price * 0.95] * n,
        "MACD": [10.0] * n,
        "MACD_Signal": [5.0] * n,
        "w52_pos": [70.0] * n,
        "roll_high_5": [price] * n,
        "roll_high_10": [price] * n,
    })


def _setup_account_session(monkeypatch, cano="12345678", acnt="01"):
    monkeypatch.setattr(config.session, "cano", cano, raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", acnt, raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "", raising=False)
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)


# ---------------------------------------------------------------------------
# 1. Per-item exception in sync_today_trades must mask account number
# ---------------------------------------------------------------------------

def test_sync_today_trades_per_item_error_masks_account_in_console(monkeypatch):
    _setup_account_session(monkeypatch, cano="12345678", acnt="01")
    printed = []
    monkeypatch.setattr(config.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(api, "get_today_history", lambda cano, acnt: {
        "rt_cd": "0",
        "output1": [{
            "odno": "0001001",
            "pdno": "005930",
            "prdt_name": "삼성전자",
            "ord_dt": "20261220",
            "ord_tmd": "100500",
            "sll_buy_dvsn_cd": "02",
            "avg_prvs": "70000",
            "tot_ccld_qty": "1",
        }],
    })
    monkeypatch.setattr(api, "get_overseas_today_history", lambda cano, acnt: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: False)
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)

    def _boom(*a, **k):
        raise RuntimeError("db write failed")

    monkeypatch.setattr(db_manager.db, "insert_trade", _boom)

    account.sync_today_trades()

    out = "\n".join(printed)
    assert "12345678" not in out, f"raw account leaked in console output: {out}"
    assert "****5678-01" in out, f"masked account missing from console output: {out}"


# ---------------------------------------------------------------------------
# 2. External domestic ETF sell in sync_today_trades must waive sell tax
# ---------------------------------------------------------------------------

def test_sync_today_trades_external_domestic_etf_sell_waives_tax(monkeypatch):
    _setup_account_session(monkeypatch, cano="12345678", acnt="01")
    monkeypatch.setattr(config.console, "print", lambda *a, **k: None)
    monkeypatch.setattr(api, "get_today_history", lambda cano, acnt: {
        "rt_cd": "0",
        "output1": [{
            "odno": "0002002",
            "pdno": "069500",
            "prdt_name": "KODEX 200",
            "ord_dt": "20261220",
            "ord_tmd": "110000",
            "sll_buy_dvsn_cd": "01",
            "avg_prvs": "42000",
            "tot_ccld_qty": "10",
        }],
    })
    monkeypatch.setattr(api, "get_overseas_today_history", lambda cano, acnt: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(api, "is_domestic_etf_etn", lambda code, name="": code == "069500")
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: False)
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(concl, "_ledger_buy_price", lambda code, acc: 40000.0)

    saved = []
    monkeypatch.setattr(db_manager.db, "insert_trade", lambda *a, **k: saved.append((a, k)) or True)

    account.sync_today_trades()

    assert len(saved) == 1
    _, kw = saved[0]
    exp_amt, exp_rate, exp_cost = trading_cost.realized_profit(40000.0, 42000.0, 10, False, is_etf=True)
    _, _, stock_cost = trading_cost.realized_profit(40000.0, 42000.0, 10, False, is_etf=False)
    assert exp_cost < stock_cost
    assert kw["cost_amt"] == pytest.approx(exp_cost)
    assert kw["profit_amt"] == int(exp_amt)
    assert kw["profit_rate"] == pytest.approx(exp_rate)


# ---------------------------------------------------------------------------
# 3. run_monte_carlo_simulation, run_walk_forward, and run_backtest propagate is_etf
# ---------------------------------------------------------------------------

def test_backtest_mc_and_wf_propagate_is_etf(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=220).strftime("%Y%m%d").tolist()
    df = _make_daily_df(dates, price=40000.0)
    monkeypatch.setattr(config.console, "print", lambda *a, **k: None)

    calls = []

    def _spy_sim(*args, **kwargs):
        calls.append(kwargs.get("is_etf"))
        return {
            "trades": [],
            "final_asset": 10_000_000.0,
            "total_return": 0.0,
            "win_trades": 0,
            "loss_trades": 0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "mdd": 0.0,
            "daily_assets": [10_000_000.0, 10_000_000.0],
        }

    monkeypatch.setattr(backtest, "simulate_strategy", _spy_sim)
    monkeypatch.setattr(backtest, "compute_price_indicators", lambda d: d)
    monkeypatch.setattr(backtest.Prompt, "ask", lambda *a, **k: "n")

    # Monte Carlo must accept and forward is_etf=True
    backtest.run_monte_carlo_simulation(
        df, 20, 10_000_000, 6.0, 70.0, False,
        -5.0, 10.0, 75.0, 4.0, 10.0, 5.0, 20,
        True, 2.0, True,
        name="KODEX 200", code="069500", days=200, runs=1, is_etf=True,
    )
    assert calls == [True]

    # Walk-Forward must accept and forward is_etf=True
    calls.clear()
    base_params = {
        "buy_score": 6.0, "buy_rsi": 70.0, "sell_score": 4.0,
        "stop_loss": -5.0, "take_profit": 10.0, "take_profit_rsi": 75.0,
        "ts_activation": 10.0, "ts_callback": 5.0, "time_stop_days": 20,
        "use_atr_stop": True, "atr_mult": 2.0, "half_tp_use": True,
        "pyramiding_max": 0,
    }
    backtest.run_walk_forward(
        df, 0, 10_000_000, False, base_params,
        name="KODEX 200", code="069500", days=200, n_splits=2, optimize_dims=["2"],
        is_etf=True,
    )
    assert calls and all(v is True for v in calls)

    # AST check: every call inside run_backtest to simulate_strategy / MC / WF passes is_etf=...
    import inspect
    src = inspect.getsource(backtest.run_backtest)
    tree = ast.parse(src)
    targets = {"simulate_strategy", "run_monte_carlo_simulation", "run_walk_forward"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in targets:
            kw_names = {kw.arg for kw in node.keywords}
            found.append((node.func.id, node.lineno, "is_etf" in kw_names))
    assert len(found) == 8, f"unexpected call count in run_backtest: {found}"
    missing = [item for item in found if not item[2]]
    assert not missing, f"run_backtest calls missing is_etf=: {missing}"


# ---------------------------------------------------------------------------
# 4. simulate_strategy & portfolio_backtest must use 5-KRW tick grid for domestic ETFs
# ---------------------------------------------------------------------------

def test_simulate_strategy_and_portfolio_backtest_use_5krw_etf_tick(monkeypatch):
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0005, raising=False)
    monkeypatch.setitem(config.SELL_STRATEGY, "TIME_STOP_USE", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "USE_ATR_STOP", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "STOP_LOSS_RATE", -10.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TAKE_PROFIT_RATE", 50.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "TAKE_PROFIT_RSI", 99.0)
    monkeypatch.setitem(config.SELL_STRATEGY, "HALF_TP_USE", False)
    monkeypatch.setitem(config.SELL_STRATEGY, "SELL_SCORE", 3.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "TREND_QUALITY_MAX", 0.0)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 100.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_VOLATILITY_TARGET", 0.0, raising=False)

    dates = ["20250102", "20250103", "20250106"]
    df = _make_daily_df(dates, price=40000.0)
    statuses = [
        (8.0, 8.0, True, "매수", ""),
        (8.0, 8.0, True, "매수", ""),
        (1.0, 1.0, False, "매도", ""),
    ]

    # Single engine: 40000 * 1.0005 = 40020 (valid 5-KRW ETF tick, would round to 40000 on 50-KRW stock tick)
    # Sell: 40000 * 0.9995 = 39980 (valid 5-KRW ETF tick, would round to 40000 on 50-KRW stock tick)
    with patch.object(backtest, "calculate_daily_status", side_effect=statuses):
        res = backtest.simulate_strategy(
            df, None, 10_000_000, 6.0, 70.0, False,
            stop_loss_rate=-10.0, sell_score=3.0, use_atr_stop_limit=False,
            half_tp_use_limit=False, is_etf=True,
        )
    buys = [t for t in res["trades"] if t["type"].startswith("매수")]
    sells = [t for t in res["trades"] if t["type"].startswith("매도")]
    assert len(buys) == 1 and buys[0]["price"] == 40020
    assert len(sells) == 1 and sells[0]["price"] == 39980

    # Portfolio engine: etf_codes={"069500"} must also use 5-KRW ticks on buy and sell
    status_map = {
        "069500": {
            "20250102": statuses[0],
            "20250103": statuses[1],
            "20250106": statuses[2],
        }
    }
    pres = pbt.run_portfolio(
        {"069500": df}, status_map, dates, initial_capital=10_000_000,
        slots=1, invest_ratio=1.0, heat_cap_pct=0.0, rank_fn="legacy",
        etf_codes={"069500"},
    )
    psells = [t for t in pres["sells"]]
    assert len(psells) == 1 and psells[0]["fill"] == 39980
    exp_profit, _ = trading_cost.net_realized_profit(40020, 39980, psells[0]["qty"], False, is_etf=True)
    assert psells[0]["profit_amt"] == pytest.approx(exp_profit)


# ---------------------------------------------------------------------------
# 5. simulate_strategy must advance prev_row when buy_price <= 0 triggers continue
# ---------------------------------------------------------------------------

def test_simulate_strategy_zero_buy_price_still_advances_prev_row(monkeypatch):
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "TREND_QUALITY_MAX", 0.0)

    dates = ["20250102", "20250103", "20250106"]
    df = _make_daily_df(dates, price=1000.0)
    df.loc[0, "close"] = 1000.0
    df.loc[1, "close"] = 1100.0
    df.loc[2, "close"] = 1200.0

    seen_prev_dates = []

    def _spy_status(row, prev_row, *args, **kwargs):
        seen_prev_dates.append(None if prev_row is None else prev_row["date"])
        if row["date"] == "20250103":
            return (8.0, 8.0, True, "매수", "")
        return (1.0, 1.0, False, "관망", "")

    real_adjust = utils.adjust_to_tick

    def _zero_on_bar1(price, is_overseas=False, is_etf=False):
        if abs(price - 1100.0) < 1e-6:
            return 0
        return real_adjust(price, is_overseas, is_etf)

    monkeypatch.setattr(utils, "adjust_to_tick", _zero_on_bar1)
    with patch.object(backtest, "calculate_daily_status", side_effect=_spy_status):
        backtest.simulate_strategy(df, None, 10_000_000, 6.0, 70.0, False)

    assert seen_prev_dates == [None, "20250102", "20250103"], (
        f"prev_row went stale after buy_price <= 0 continue: {seen_prev_dates}"
    )
