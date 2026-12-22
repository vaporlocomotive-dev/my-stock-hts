"""Round 7 TDD regression tests (verified via Gemini Helium High audit + live probes).

1. config.py mask_sensitive():
   - JSON/dict token, refresh_token, id_token (while preserving benign "token" logs)
   - Unquoted integer CANO and hyphenated accountNo
   - Non-Bearer Authorization header value (e.g. Basic)
2. brokers/toss_api.py resolve_account_seq():
   - Mismatch error log uses core.session._mask_account (last 4 digits only)
3. api/quotes/price.py resolve_overseas_exchange():
   - Toss get_stock() returns "NASDAQ" (live-verified on AAPL & TQQQ) / "ARCA" / "PCX"
     or unknown strings like "US"; must normalize to NAS/NYS/AMS or fall through
     without poisoning disk cache.
4. modules/benchmark.py buy_hold() + backtest.py + portfolio_backtest.py:
   - Waives domestic ETF sell tax when is_etf=True (bool or per-frame sequence).
5. api/toss.py:
   - _toss_daily_chart_with_tv_fallback() yfinance fallback drops NaN close & dup date
   - _toss_revise_cancel() domestic full-revise returns rt_cd='1' when mod_qty unresolved
6. brokers/toss_api.py _cross_process_token_lock():
   - SQLite lock timeout >= 20.0 (> HTTP timeout 15s) and logs failure at WARNING.
7. tools/pilot_ctl.py _inspect_sqlite():
   - Opens live pilot SQLite DB read-only (mode=ro, uri=True).
"""
import logging
from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest

import api
import config
from api import toss as api_toss
from api.quotes import price as api_price
from brokers import toss_api
from modules import benchmark, portfolio_backtest as pbt
from tools import pilot_ctl


# ---------------------------------------------------------------------------
# 1. config.py mask_sensitive()
# ---------------------------------------------------------------------------

def test_mask_sensitive_json_token_account_and_non_bearer_auth():
    assert "abc123" not in config.mask_sensitive('{"token": "abc123"}')
    assert "rt999" not in config.mask_sensitive("{'refresh_token': 'rt999'}")
    assert "idt777" not in config.mask_sensitive('{"id_token": "idt777"}')

    out_cano = config.mask_sensitive('{"CANO": 12345678}')
    assert "12345678" not in out_cano and "5678" in out_cano

    out_acc = config.mask_sensitive('{"accountNo": "123-4567-8901"}')
    assert "123-4567" not in out_acc and "8901" in out_acc

    out_acc_hy = config.mask_sensitive('{"accountNo": "12345678-01"}')
    assert "5678" not in out_acc_hy and "78-01" in out_acc_hy

    out_acc_hy2 = config.mask_sensitive('{"accountNo": "123-4567-89-01"}')
    assert "4567" not in out_acc_hy2 and "89-01" in out_acc_hy2

    out_auth = config.mask_sensitive("Authorization: Basic dXNlcjpwYXNz")
    assert "dXNlcjpwYXNz" not in out_auth and "***MASKED***" in out_auth

    out_auth_q = config.mask_sensitive('Authorization: "Basic dXNlcjpwYXNz"')
    assert "dXNlcjpwYXNz" not in out_auth_q and "***MASKED***" in out_auth_q

    # 4자리 미만/쿼리스트링 짧은 계좌번호도 평문으로 남지 않는다
    assert "123" not in config.mask_sensitive('{"accountNo": "123"}')
    assert "123" not in config.mask_sensitive('{"CANO": 123}')
    assert "123" not in config.mask_sensitive('CANO=123')

    # Benign prose containing "token" must remain untouched
    benign = "[Info] Token bucket refilled cleanly"
    assert config.mask_sensitive(benign) == benign


# ---------------------------------------------------------------------------
# 2. brokers/toss_api.py resolve_account_seq() mismatch log masking
# ---------------------------------------------------------------------------

def test_resolve_account_seq_mismatch_uses_mask_account(monkeypatch, caplog):
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "toss_account_seq", None, raising=False)
    monkeypatch.setattr(config.session, "toss_acc_num", "9876543210", raising=False)
    monkeypatch.setattr(
        toss_api,
        "get_accounts",
        lambda: [{"accountNo": "1234567890", "accountSeq": 1}],
    )
    with caplog.at_level(logging.ERROR):
        seq = toss_api.resolve_account_seq(force=True)
    assert seq is None
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "123***" not in msg
    assert "987***" not in msg
    assert "******7890" in msg
    assert "******3210" in msg


# ---------------------------------------------------------------------------
# 3. api/quotes/price.py resolve_overseas_exchange() Toss normalization & guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw_market, expected", [
    ("NASDAQ", "NAS"),
    ("NYSE", "NYS"),
    ("AMEX", "AMS"),
    ("ARCA", "AMS"),
    ("PCX", "AMS"),
])
def test_resolve_overseas_exchange_normalizes_toss_market_names(monkeypatch, raw_market, expected):
    monkeypatch.setattr(config.session, "is_toss", True, raising=False)
    monkeypatch.setattr(config.session, "exchange_cache", {}, raising=False)
    saved = []
    monkeypatch.setattr(config.session, "update_cache_and_save", lambda c, e: saved.append((c, e)))
    monkeypatch.setattr(api_price, "_has_tv_screener", lambda: False)
    monkeypatch.setattr(api, "yf_ticker_call", lambda *a, **k: None)

    with patch("brokers.toss_api.get_stock", return_value={"market": raw_market}):
        res = api_price.resolve_overseas_exchange("TQQQ")
    assert res == expected
    assert saved == [("TQQQ", expected)]


def test_us_excd_normalize_maps_toss_market_names():
    from api import sessions
    assert sessions.us_excd_normalize("NASDAQ") == "NAS"
    assert sessions.us_excd_normalize("ARCA") == "AMS"
    assert sessions.us_excd_normalize("PCX") == "AMS"
    # 모르는 값은 그대로 둔다(캐시 오염 방지는 호출부에서 검증)
    assert sessions.us_excd_normalize("US") == "US"


def test_resolve_overseas_exchange_does_not_cache_unknown_toss_market(monkeypatch):
    monkeypatch.setattr(config.session, "is_toss", True, raising=False)
    monkeypatch.setattr(config.session, "exchange_cache", {}, raising=False)
    saved = []
    monkeypatch.setattr(config.session, "update_cache_and_save", lambda c, e: saved.append((c, e)))
    monkeypatch.setattr(api_price, "_has_tv_screener", lambda: False)
    monkeypatch.setattr(api, "yf_ticker_call", lambda *a, **k: "NMS")

    with patch("brokers.toss_api.get_stock", return_value={"market": "US"}):
        res = api_price.resolve_overseas_exchange("AAPL")
    assert res == "NAS"
    assert saved == [("AAPL", "NAS")]
    assert ("AAPL", "US") not in saved


# ---------------------------------------------------------------------------
# 4. modules/benchmark.py buy_hold() ETF tax parity + callers
# ---------------------------------------------------------------------------

def test_benchmark_buy_hold_waives_tax_for_domestic_etf():
    df = pd.DataFrame({
        "date": ["20250102", "20250103"],
        "close": [10000.0, 10000.0],
    })
    ret_etf, _ = benchmark.buy_hold([df], "20250102", "20250103", is_etf=True)
    ret_stk, _ = benchmark.buy_hold([df], "20250102", "20250103", is_etf=False)
    exp_etf_ret = -(2 * int(10000 * config.BUY_FEE_RATE)) / 10000 * 100
    assert ret_etf == pytest.approx(exp_etf_ret)
    assert ret_etf > ret_stk

    # Per-frame sequence support (mixed stock + ETF portfolio)
    ret_mix, _ = benchmark.buy_hold([df, df], "20250102", "20250103", is_etf=[True, False])
    assert ret_mix == pytest.approx((ret_etf + ret_stk) / 2.0)

    # portfolio_backtest.benchmark_rows forwards etf_codes flags
    with patch("modules.benchmark.buy_hold", return_value=(0.0, 0.0)) as bh_mock, \
         patch("modules.benchmark.index_return", return_value=(None, None)):
        pbt.benchmark_rows({"069500": df, "005930": df}, ["20250102", "20250103"], etf_codes={"069500"})
    assert bh_mock.call_args.kwargs.get("is_etf") == [True, False]


# ---------------------------------------------------------------------------
# 5. api/toss.py yfinance NaN/dup cleanup & domestic revise qty guard
# ---------------------------------------------------------------------------

def test_toss_daily_yf_fallback_drops_nan_close_and_dup_dates(monkeypatch):
    small = pd.DataFrame({
        "date": [f"202501{i:02d}" for i in range(1, 21)],
        "open": [10.0] * 20, "high": [10.0] * 20, "low": [10.0] * 20,
        "close": [10.0] * 20, "volume": [100] * 20,
    })
    small.attrs["exhausted"] = False

    idx = pd.to_datetime(
        ["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03"]
        + [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-06", periods=30)]
    )
    closes = [10.0, 11.0, 12.0, float("nan")] + [13.0] * 30
    yf_raw = pd.DataFrame({
        "Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": [100] * len(idx),
    }, index=idx)

    import modules.analysis as analysis_mod
    monkeypatch.setattr(api_toss, "_toss_chart_data", lambda *a, **k: small)
    monkeypatch.setattr(analysis_mod, "fetch_overseas_daily_via_tvdatafeed", lambda code: None)
    monkeypatch.setattr(api, "fetch_yfinance_data", lambda code, period="2y": yf_raw)

    out = api_toss._toss_daily_chart_with_tv_fallback("TQQQ", True)
    assert out is not None and not out.empty
    assert out.attrs.get("source") == "YFINANCE"
    assert out["close"].isna().sum() == 0
    assert out["date"].is_unique
    row_0102 = out[out["date"] == "20250102"]
    assert float(row_0102["close"].iloc[0]) == 12.0


def test_toss_revise_cancel_domestic_unresolved_qty_fails_fast(monkeypatch):
    monkeypatch.setattr(toss_api, "get_order", lambda org_no: {})
    with patch.object(toss_api, "modify_order") as mod_mock:
        res = api_toss._toss_revise_cancel("domestic", "modify", "ORD1", "005930", 0, 70000, "00")
    mod_mock.assert_not_called()
    assert res["rt_cd"] == "1"


# ---------------------------------------------------------------------------
# 6. brokers/toss_api.py _cross_process_token_lock timeout & WARNING log
# ---------------------------------------------------------------------------

def test_cross_process_token_lock_timeout_and_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    seen_timeouts = []

    class _FakeConn:
        def execute(self, sql):
            if sql == "BEGIN EXCLUSIVE":
                raise sqlite3.OperationalError("database is locked")

        def close(self):
            pass

    def _fake_connect(path, timeout=None, isolation_level=None):
        seen_timeouts.append(timeout)
        return _FakeConn()

    monkeypatch.setattr(toss_api.sqlite3, "connect", _fake_connect)
    with caplog.at_level(logging.WARNING):
        with toss_api._cross_process_token_lock():
            pass

    assert seen_timeouts and seen_timeouts[0] >= 20.0
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


# ---------------------------------------------------------------------------
# 7. tools/pilot_ctl.py _inspect_sqlite opens DB strictly read-only
# ---------------------------------------------------------------------------

def test_pilot_ctl_inspect_sqlite_uses_read_only_uri(tmp_path, monkeypatch):
    db_file = tmp_path / "sample.sqlite"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute("CREATE TABLE t (x INT)")
        conn.commit()

    calls = []
    real_connect = pilot_ctl.sqlite3.connect

    def _spy_connect(target, *args, **kwargs):
        calls.append((str(target), kwargs.get("uri", False)))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(pilot_ctl.sqlite3, "connect", _spy_connect)
    assert pilot_ctl._inspect_sqlite(db_file) == "ok"
    assert calls and "mode=ro" in calls[0][0] and calls[0][1] is True


# ---------------------------------------------------------------------------
# 8. modules/telegram_bot.py _cmd_profit scopes trades to target_account
#    (Pi DeepSeek 4.1 Flash High audit)
# ---------------------------------------------------------------------------

def test_cmd_profit_scopes_trades_to_target_account(monkeypatch):
    from unittest.mock import MagicMock
    from modules import account, analysis, db_manager
    from modules.telegram_bot import TelegramCommander

    monkeypatch.setattr(config.session, "cano", "11111111", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "99999999", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01", raising=False)

    cmd = object.__new__(TelegramCommander)
    cmd._send_reply = lambda *a, **k: None
    cmd._trade_cache = {}
    import threading
    cmd._trade_cache_lock = threading.Lock()
    cmd.trader = MagicMock()
    cmd.trader._refine_trade_records.side_effect = lambda x: x
    cmd.trader._calculate_statistics.return_value = {"sell_trades_exist": False, "total_profit": 0}

    seen_accounts = []

    def _spy_get_trades(*args, **kwargs):
        seen_accounts.append(kwargs.get("account"))
        return []

    monkeypatch.setattr(account, "get_asset_status_data", lambda *a, **k: {"tot_asset": 0, "sec_buy": 0, "sec_pl": 0})
    monkeypatch.setattr(analysis, "get_domestic_index_data", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(db_manager.db, "get_daily_asset", lambda *a, **k: 0)
    monkeypatch.setattr(db_manager.db, "get_trades", _spy_get_trades)

    cmd._cmd_profit(["d"])
    assert seen_accounts == ["99999999-01"], f"expected auto account scope, got {seen_accounts}"


# ---------------------------------------------------------------------------
# 9. modules/auto_trade/conclusion.py external sell partial-fill P/L update
#    (Pi DeepSeek 4.1 Flash High audit)
# ---------------------------------------------------------------------------

def test_conclusion_external_sell_partial_fill_updates_profit_and_cost(monkeypatch):
    from datetime import datetime
    from core import trading_cost
    from modules import db_manager
    from modules.auto_trade import conclusion as concl

    today_compact = datetime.now().strftime("%Y%m%d")

    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "cano", "12345678", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "", raising=False)
    monkeypatch.setattr(api, "is_domestic_etf_etn", lambda *a, **k: False)
    monkeypatch.setattr(api, "send_telegram_message", lambda *a, **k: True)
    monkeypatch.setattr(api, "get_overseas_today_history", lambda *a, **k: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(api, "get_today_history", lambda *a, **k: {
        "rt_cd": "0",
        "output1": [{
            "odno": "0009001",
            "pdno": "005930",
            "prdt_name": "삼성전자",
            "ord_dt": today_compact,
            "ord_tmd": "100500",
            "sll_buy_dvsn_cd": "01",
            "sll_buy_dvsn_cd_name": "매도",
            "avg_prvs": "11000",
            "tot_ccld_qty": "5",
        }],
    })
    monkeypatch.setattr(concl, "_ledger_buy_price", lambda code, acc: 10000.0)
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_trades", lambda *a, **k: [])

    updated = []
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: updated.append((a, k)) or True)

    mon = concl.ConclusionMonitor()
    mon.order_status[("12345678", today_compact, "0009001")] = 3
    mon._check_conclusions(initial=True)

    assert len(updated) == 1
    _, kw = updated[0]
    exp_amt, exp_rate, exp_cost = trading_cost.realized_profit(10000.0, 11000.0, 5, False, is_etf=False)
    assert kw["qty"] == 5
    assert kw["profit_amt"] == int(exp_amt)
    assert kw["profit_rate"] == pytest.approx(exp_rate)
    assert kw["cost_amt"] == pytest.approx(exp_cost)


# ---------------------------------------------------------------------------
# 10. modules/db_manager.py update_trade returns bool & conclusion retries
#     (Pi DeepSeek 4.1 Flash High audit)
# ---------------------------------------------------------------------------

def test_db_update_trade_returns_bool_and_conclusion_retries_on_failure(tmp_path, monkeypatch):
    from datetime import datetime
    from modules import db_manager
    from modules.auto_trade import conclusion as concl

    monkeypatch.setattr(config, "DB_FILE_PATH", str(tmp_path / "t.db"), raising=False)
    db = db_manager.DBManager()
    db.insert_trade("매수", "005930", "삼성전자", 1, 70000, "ORD_BOOL", order_status="체결")
    assert db.update_trade("ORD_BOOL", qty=2, where_status="체결") is True

    class _FailCursor:
        def execute(self, *a, **k):
            raise sqlite3.OperationalError("disk I/O error")

    class _FailConn:
        def cursor(self):
            return _FailCursor()

    monkeypatch.setattr(db, "_get_conn", lambda: _FailConn())
    assert db.update_trade("ORD_BOOL", qty=3, where_status="체결") is False
    db.close_all_connections()

    # ConclusionMonitor must NOT advance order_status when update_trade returns False
    today_compact = datetime.now().strftime("%Y%m%d")
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "cano", "12345678", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "", raising=False)
    monkeypatch.setattr(api, "get_overseas_today_history", lambda *a, **k: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(api, "get_today_history", lambda *a, **k: {
        "rt_cd": "0",
        "output1": [{
            "odno": "0009002",
            "pdno": "005930",
            "prdt_name": "삼성전자",
            "ord_dt": today_compact,
            "ord_tmd": "101000",
            "sll_buy_dvsn_cd": "02",
            "avg_prvs": "70000",
            "tot_ccld_qty": "5",
        }],
    })
    sent = []
    monkeypatch.setattr(api, "send_telegram_message", lambda msg: sent.append(msg))
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: False)

    mon = concl.ConclusionMonitor()
    order_key = ("12345678", today_compact, "0009002")
    mon.order_status[order_key] = 3
    _, has_err = mon._check_conclusions(initial=False)
    assert has_err is True
    assert mon.order_status[order_key] == 3
    assert sent == []


# ---------------------------------------------------------------------------
# 11. api/yf_quotes.py get_yf_fast_info sanitizes NaN & rejects nonpositive px
#     (Pi DeepSeek 4.1 Flash High audit)
# ---------------------------------------------------------------------------

def test_yf_fast_info_sanitizes_nan_volume_and_year_high_and_rejects_nonpositive_price(monkeypatch):
    from types import SimpleNamespace
    from api import yf_quotes

    monkeypatch.setattr(yf_quotes, "_get_micro_cache", lambda *a, **k: None)
    monkeypatch.setattr(yf_quotes, "_set_micro_cache", lambda *a, **k: None)
    monkeypatch.setattr(yf_quotes, "_fast_info_via_tvdatafeed", lambda sym: None)

    monkeypatch.setattr(
        yf_quotes.yf,
        "Ticker",
        lambda code: SimpleNamespace(fast_info=SimpleNamespace(
            last_price=50.0,
            regular_market_previous_close=49.0,
            last_volume=float("nan"),
            year_high=float("nan"),
        )),
    )
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    got = yf_quotes.get_yf_fast_info("AAPL")
    assert got is not None
    assert got["last_volume"] == 0
    assert got["year_high"] is None

    for bad_px in (0.0, -5.0, float("nan")):
        monkeypatch.setattr(
            yf_quotes.yf,
            "Ticker",
            lambda code, px=bad_px: SimpleNamespace(fast_info=SimpleNamespace(
                last_price=px,
                regular_market_previous_close=49.0,
                last_volume=100,
                year_high=60.0,
            )),
        )
        assert yf_quotes.get_yf_fast_info("AAPL") is None

