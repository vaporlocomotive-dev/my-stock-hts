"""Regression tests for trading, security, concurrency, and API audit fixes (2026-12-19)."""
import logging
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import api
import config
from api import charts as api_charts
from api import toss as api_toss
from brokers import toss_api
from core import context, trading_cost, utils
from modules import analysis, db_manager, journal_sync, paper_broker, web_dashboard
from modules.auto_trade.common import OrderStatus
from modules.auto_trade.conclusion import ConclusionMonitor
from modules.auto_trade.engine import OrderManager
from modules.reserved_order_monitor import ReservedOrderMonitor


# =========================================================================
# 1. OrderManager.manage_unfilled_orders() runs inside AccountContext(auto_cano)
# =========================================================================
def test_manage_unfilled_orders_uses_auto_account_context(monkeypatch):
    monkeypatch.setattr(config.session, "cano", "11112222")
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01")
    monkeypatch.setattr(config.session, "auto_cano", "99998888")
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01")

    context.trade_context.use_auto_account = False

    fake_trader = SimpleNamespace(
        is_market_open=lambda: True,
        pending_restore_ok=False,
        log=lambda *a, **k: None,
    )
    om = OrderManager(fake_trader)
    monkeypatch.setattr(om, "_check_break_survivors", lambda *a, **k: None)

    observed = []

    def fake_get_unfilled():
        observed.append(getattr(context.trade_context, "use_auto_account", False))
        return []

    monkeypatch.setattr(api, "get_unfilled_orders", fake_get_unfilled)

    om.manage_unfilled_orders()

    assert observed == [True]
    assert getattr(context.trade_context, "use_auto_account", False) is False
    assert fake_trader.pending_restore_ok is True


# =========================================================================
# 2. ConclusionMonitor._check_conclusions & _handle_simulation_fill fixes
# =========================================================================
def test_check_conclusions_does_not_advance_order_status_on_check_trade_exists_error(monkeypatch):
    mon = ConclusionMonitor()
    monkeypatch.setattr(mon, "order_status", {})
    monkeypatch.setattr(mon, "cancel_status", {})

    monkeypatch.setattr(config.session, "is_paper", False)
    monkeypatch.setattr(config.session, "is_toss", False)
    monkeypatch.setattr(config.session, "cano", "11112222")
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01")
    monkeypatch.setattr(config.session, "auto_cano", "11112222")
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01")

    monkeypatch.setattr(db_manager.db, "get_all_stock_strategies", lambda: [])
    monkeypatch.setattr(
        api,
        "get_today_history",
        lambda cano, acnt, retries=0: {
            "rt_cd": "0",
            "output1": [
                {
                    "odno": "00001234",
                    "pdno": "005930",
                    "prdt_name": "삼성전자",
                    "ord_qty": "10",
                    "tot_ccld_qty": "10",
                    "cncl_cfrm_qty": "0",
                    "rmn_qty": "0",
                    "avg_prvs": "70000",
                    "sll_buy_dvsn_cd_name": "매수",
                    "ord_dt": "20261219",
                    "ord_tmd": "093000",
                }
            ],
        },
    )
    monkeypatch.setattr(
        api,
        "get_overseas_today_history",
        lambda cano, acnt, retries=0: {"rt_cd": "0", "output": []},
    )
    monkeypatch.setattr(
        db_manager.db,
        "get_trade_by_odno",
        lambda odno, on_date=None: {
            "type": "매수(AUTO)",
            "code": "005930",
            "name": "삼성전자",
            "price": 70000.0,
            "reason": "테스트",
            "time": "2026-12-19 09:29:59",
        },
    )
    monkeypatch.setattr(
        db_manager.db,
        "check_trade_exists",
        MagicMock(side_effect=RuntimeError("db locked")),
    )
    insert_mock = MagicMock()
    monkeypatch.setattr(db_manager.db, "insert_trade", insert_mock)

    fake_trader = MagicMock()
    import modules.auto_trade as at_pkg
    monkeypatch.setattr(at_pkg, "AutoTrader", lambda: fake_trader)

    rate_limited, has_error = mon._check_conclusions(initial=True)

    assert rate_limited is False
    assert has_error is True
    assert ("11112222", "20261219", "00001234") not in mon.order_status
    assert mon.order_status == {}
    insert_mock.assert_not_called()


def test_handle_simulation_fill_discards_odno_on_check_trade_exists_error(monkeypatch):
    mon = ConclusionMonitor()
    monkeypatch.setattr(mon, "processed_sim_fills", set())

    trader = MagicMock()
    monkeypatch.setattr(
        db_manager.db,
        "check_trade_exists",
        MagicMock(side_effect=RuntimeError("db unavailable")),
    )
    insert_mock = MagicMock()
    monkeypatch.setattr(db_manager.db, "insert_trade", insert_mock)

    trade = {"type": "매수(AUTO)", "name": "삼성전자", "price": 70000.0}
    mon._handle_simulation_fill(
        trader,
        trade,
        "P_ERR_001",
        "005930",
        10,
        "가상 체결 원장 확인",
        confirmed_fill={"price": 70000.0, "qty": 10},
    )

    assert "P_ERR_001" not in mon.processed_sim_fills
    insert_mock.assert_not_called()
    trader.update_order_status.assert_not_called()


def test_handle_simulation_fill_marks_partial_fill_cancel_as_canceled(monkeypatch):
    mon = ConclusionMonitor()
    monkeypatch.setattr(mon, "processed_sim_fills", set())

    trader = MagicMock()
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: False)
    monkeypatch.setattr(db_manager.db, "insert_trade", MagicMock())
    monkeypatch.setattr(db_manager.db, "update_trade", MagicMock())
    monkeypatch.setattr(db_manager.db, "get_all_stock_strategies", lambda: [])
    monkeypatch.setattr(api, "get_current_price_data", lambda *a, **k: {"rt_cd": "1"})
    monkeypatch.setattr(api, "send_telegram_message", MagicMock())

    trade = {
        "type": "매도(AUTO)",
        "name": "삼성전자",
        "price": 70000.0,
        "buy_price": 65000.0,
    }
    mon._handle_simulation_fill(
        trader,
        trade,
        "P_PART_CAN_001",
        "005930",
        5,
        "가상 체결 원장 확인",
        confirmed_fill={"price": 70000.0, "qty": 5, "status": "cancelled"},
    )

    trader.update_order_status.assert_called_once_with(
        "005930", "P_PART_CAN_001", OrderStatus.CANCELED
    )


# =========================================================================
# 3. Reserved order atomic status CAS & _execute_order abort on canceled
# =========================================================================
def test_reserved_order_expected_status_and_execute_order_aborts_when_canceled(tmp_path, monkeypatch):
    test_db_path = tmp_path / "reserved_cas.db"
    monkeypatch.setattr(config, "DB_FILE_PATH", str(test_db_path))
    local_db = db_manager.DBManager()
    try:
        local_db.insert_reserved_order(
            cano="11112222",
            acnt="01",
            market="KR",
            order_type="buy",
            code="005930",
            name="삼성전자",
            qty=10,
            order_price=70000,
            condition_type="PRICE_UP",
            target_price=70000,
            target_time="",
        )
        row = local_db.execute_query(
            "SELECT * FROM reserved_orders ORDER BY id DESC LIMIT 1", fetch="one"
        )
        order_id = row["id"]

        assert local_db.update_reserved_order_status(order_id, "CANCELED") is True

        # CAS with expected_status='PENDING' must fail and preserve 'CANCELED'
        ok = local_db.update_reserved_order_status(
            order_id, "PROCESSING", expected_status="PENDING"
        )
        assert ok is False
        after = local_db.execute_query(
            "SELECT status FROM reserved_orders WHERE id=?", (order_id,), fetch="one"
        )
        assert after["status"] == "CANCELED"

        # ReservedOrderMonitor._execute_order must abort without calling api.place_order
        monkeypatch.setattr(db_manager, "db", local_db)
        place_mock = MagicMock()
        monkeypatch.setattr(api, "place_order", place_mock)

        order_dict = dict(row)
        ReservedOrderMonitor()._execute_order(order_dict, "목표가 도달")

        place_mock.assert_not_called()
        after_exec = local_db.execute_query(
            "SELECT status FROM reserved_orders WHERE id=?", (order_id,), fetch="one"
        )
        assert after_exec["status"] == "CANCELED"
    finally:
        local_db.close_all_connections()


# =========================================================================
# 4. core/trading_cost.py domestic ETF tax exemption & paper_broker.reset()
# =========================================================================
def test_trading_cost_domestic_etf_exempts_sell_tax():
    amount = 10_000_000
    etf_fee = trading_cost.sell_fee(amount, is_overseas=False, is_etf=True)
    stock_fee = trading_cost.sell_fee(amount, is_overseas=False, is_etf=False)

    assert etf_fee == int(amount * config.BUY_FEE_RATE)
    assert stock_fee == int(amount * config.SELL_FEE_RATE)
    assert etf_fee < stock_fee

    rt_etf = trading_cost.round_trip_cost(10_000, 10_000, 1000, is_overseas=False, is_etf=True)
    rt_stock = trading_cost.round_trip_cost(10_000, 10_000, 1000, is_overseas=False, is_etf=False)
    assert rt_etf == trading_cost.buy_fee(amount, False) + etf_fee
    assert rt_stock == trading_cost.buy_fee(amount, False) + stock_fee
    assert rt_etf < rt_stock


def test_paper_broker_reset_clears_paper_orders(tmp_path, monkeypatch):
    paper_db_path = tmp_path / "paper_reset.db"
    monkeypatch.setattr(config, "DB_FILE_PATH", str(paper_db_path))
    monkeypatch.setattr(config, "PAPER_DB_FILE_PATH", str(paper_db_path))
    local_db = db_manager.DBManager()
    try:
        monkeypatch.setattr(paper_broker, "_db", lambda: local_db)
        monkeypatch.setattr(paper_broker, "_clear_daily_baseline", lambda: None)
        monkeypatch.setattr(paper_broker, "_clear_restricted_stocks", lambda: [])

        paper_broker.init_tables()
        with local_db.transaction() as cur:
            cur.execute(
                "INSERT INTO paper_orders (odno, code, name, side, qty, price, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("P_RESET_1", "005930", "삼성전자", "buy", 5, 70000.0, "open"),
            )
        assert local_db.execute_query("SELECT COUNT(*) FROM paper_orders", fetch="one")[0] == 1

        paper_broker.reset(seed=5_000_000)

        assert local_db.execute_query("SELECT COUNT(*) FROM paper_orders", fetch="one")[0] == 0
    finally:
        local_db.close_all_connections()


# =========================================================================
# 5. modules/journal_sync.py _run_db routes through db.execute_custom
# =========================================================================
def test_journal_sync_run_db_uses_execute_custom_on_proxy(monkeypatch):
    sentinel_conn = object()
    called = []

    class FakeRealDB:
        def _get_conn(self):
            return sentinel_conn

    class FakeProxy:
        def __init__(self):
            self._real_db = FakeRealDB()

        def _get_conn(self):
            raise AssertionError("direct _get_conn() on proxy must not be called")

        def execute_custom(self, func, *args, **kwargs):
            called.append("execute_custom")
            return func(*args, **kwargs)

    monkeypatch.setattr(db_manager, "db", FakeProxy())

    res = journal_sync._run_db(lambda conn: ("ok", conn))

    assert called == ["execute_custom"]
    assert res == ("ok", sentinel_conn)


# =========================================================================
# 6. config.SensitiveDataFilter masks exc_info, case-insensitive hints, single-quoted CANO
# =========================================================================
def test_sensitive_data_filter_masks_exc_info_and_case_insensitive_patterns():
    filt = config.SensitiveDataFilter()

    # Case-insensitive hints & single-quoted CANO in message
    samples = [
        ("req API_KEY=my_secret_key_123 done", "my_secret_key_123", "API_KEY=***MASKED***"),
        ("auth bearer tok_AbCdEf12345 failed", "tok_AbCdEf12345", "bearer ***MASKED***"),
        ("query Cano=12345678&ok=1", "12345678", "Cano=****5678"),
        ("header X-API-KEY: skm_live_99999", "skm_live_99999", "X-API-KEY: ***MASKED***"),
        ("body {'CANO': '12345678', 'x': 1}", "12345678", "'CANO': '****5678'"),
    ]
    for raw, secret, expected_part in samples:
        rec = logging.LogRecord("test", logging.ERROR, __file__, 1, raw, (), None)
        assert filt.filter(rec) is True
        assert secret not in rec.getMessage()
        assert expected_part in rec.getMessage()

    # Secrets inside exc_info traceback
    try:
        raise RuntimeError(
            "boom API_KEY=tb_secret_1 bearer tb_tok_2 Cano=87654321 "
            "X-API-KEY: tb_hdr_3 {'CANO': '12345678'}"
        )
    except RuntimeError:
        exc_info = sys.exc_info()

    rec_tb = logging.LogRecord("test", logging.ERROR, __file__, 1, "failed", (), exc_info)
    assert filt.filter(rec_tb) is True
    assert rec_tb.exc_info is None
    assert rec_tb.exc_text is not None
    for leaked in ("tb_secret_1", "tb_tok_2", "87654321", "tb_hdr_3", "12345678"):
        assert leaked not in rec_tb.exc_text
    assert "API_KEY=***MASKED***" in rec_tb.exc_text
    assert "bearer ***MASKED***" in rec_tb.exc_text
    assert "Cano=****4321" in rec_tb.exc_text
    assert "X-API-KEY: ***MASKED***" in rec_tb.exc_text
    assert "'CANO': '****5678'" in rec_tb.exc_text


# =========================================================================
# 7. modules/web_dashboard.py _delete_target_name & update_chart_index
# =========================================================================
def test_web_dashboard_delete_target_name_and_chart_index(tmp_path, monkeypatch):
    assert web_dashboard._delete_target_name("/foo\x00.png") is None
    assert web_dashboard._delete_target_name("/foo%00.png") is None
    assert web_dashboard._delete_target_name("/.png") is None
    assert web_dashboard._delete_target_name("/.PNG") is None
    assert web_dashboard._delete_target_name("/chart_005930.png") == "chart_005930.png"

    chart_file = tmp_path / "chart_005930_daily.png"
    chart_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(web_dashboard, "resolve_stock_name", lambda code, is_ovs: "삼성전자")
    monkeypatch.setattr(web_dashboard, "_thumb_src", lambda d, fn, mt: fn)

    web_dashboard.update_chart_index(str(tmp_path))

    html_text = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'data-src="chart_005930_daily.png?v=' in html_text
    assert "addEventListener('click'" in html_text
    assert "cardClick(" not in html_text
    assert "innerHTML" not in html_text


# =========================================================================
# 8. brokers/toss_api.py 429 X-RateLimit-Reset clamp & _cross_process_token_lock
# =========================================================================
@pytest.mark.parametrize(
    "header_builder, expected_sleep",
    [
        (lambda now: str(int(now + 120)), 60.0),          # epoch seconds > 60s -> clamp 60
        (lambda now: str(int(now + 12)), 12.0),           # epoch seconds within [1, 60]
        (lambda now: str(int(now - 5)), 1.0),             # epoch seconds in past -> clamp 1
        (lambda now: str(int((now + 120) * 1000)), 60.0), # epoch ms > 60s -> clamp 60
        (lambda now: str(int((now + 8) * 1000)), 8.0),    # epoch ms within [1, 60]
        (lambda now: str(int((now - 5) * 1000)), 1.0),    # epoch ms in past -> clamp 1
    ],
)
def test_toss_api_429_ratelimit_reset_epoch_clamped(monkeypatch, header_builder, expected_sleep):
    fixed_now = 1_750_000_000.0
    monkeypatch.setattr(config.session, "is_paper", False)
    monkeypatch.setattr(toss_api, "get_access_token", lambda *a, **k: "fake-token")
    monkeypatch.setattr(toss_api, "_throttle", lambda group: None)
    monkeypatch.setattr(toss_api.time, "time", lambda: fixed_now)

    slept = []
    cooldowns = []
    monkeypatch.setattr(toss_api.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(toss_api, "_note_rate_limited", lambda g, w: cooldowns.append(w))

    resp_429 = SimpleNamespace(
        status_code=429,
        headers={"X-RateLimit-Reset": header_builder(fixed_now)},
        text="rate limited",
    )
    resp_200 = SimpleNamespace(
        status_code=200,
        headers={},
        text='{"result": {"ok": true}}',
        json=lambda: {"result": {"ok": True}},
    )
    responses = iter([resp_429, resp_200])
    monkeypatch.setattr(toss_api.requests, "get", lambda *a, **k: next(responses))

    result = toss_api._request("GET", "/v1/test", "QUOTE", account=False, retries=1)

    assert result == {"ok": True}
    assert len(slept) == 1
    assert slept[0] == pytest.approx(expected_sleep)
    assert 1.0 <= slept[0] <= 60.0
    assert cooldowns == [pytest.approx(expected_sleep)]


def test_cross_process_token_lock_propagates_inner_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))

    with pytest.raises(ValueError, match="inner failure"):
        with toss_api._cross_process_token_lock():
            raise ValueError("inner failure")

    # Lock must be cleanly released so re-entering succeeds immediately
    with toss_api._cross_process_token_lock():
        pass


# =========================================================================
# 9. api/toss.py _toss_chart_data partial page-2 error & overseas 1m handling
# =========================================================================
def test_toss_chart_data_daily_page2_error_marks_partial_and_skips_seed_set(monkeypatch):
    base_dt = datetime(2026, 5, 1)
    page1_candles = [
        {
            "timestamp": (base_dt + timedelta(days=i)).strftime("%Y-%m-%dT00:00:00+09:00"),
            "openPrice": 100.0,
            "highPrice": 105.0,
            "lowPrice": 95.0,
            "closePrice": 102.0,
            "volume": 1000,
        }
        for i in range(200)
    ]

    calls = {"n": 0}

    def fake_get_candles(code, interval="1d", count=200, before=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"candles": page1_candles, "nextBefore": "cursor_page2"}
        raise toss_api.TossApiError("rate-limit-exceeded", "429", status=429)

    monkeypatch.setattr(toss_api, "get_candles", fake_get_candles)
    monkeypatch.setattr(api, "_toss_seed_extend", lambda *a, **k: None)
    seed_set_mock = MagicMock()
    monkeypatch.setattr(api, "_toss_seed_set", seed_set_mock)

    df = api_toss._toss_chart_data("005930", period_type="daily", is_overseas=False)

    assert calls["n"] == 2
    assert len(df) == 200
    assert df.attrs.get("partial") is True
    seed_set_mock.assert_not_called()


def test_toss_chart_data_overseas_1m_drops_nat_and_keeps_us_session(monkeypatch):
    # US regular session (ET 2026-12-18) falls at 23:31 KST and 02:00 KST next day,
    # both completely outside KRX 09:00-15:30 bounds.
    candles = [
        {
            "timestamp": "not-a-valid-timestamp",
            "openPrice": 200.0,
            "highPrice": 201.0,
            "lowPrice": 199.0,
            "closePrice": 200.5,
            "volume": 100,
        },
        {
            "timestamp": "2026-12-17T23:31:00+09:00",  # previous ET day (2026-12-17)
            "openPrice": 198.0,
            "highPrice": 199.0,
            "lowPrice": 197.0,
            "closePrice": 198.5,
            "volume": 500,
        },
        {
            "timestamp": "2026-12-18T23:31:00+09:00",  # ET 2026-12-18 09:31
            "openPrice": 200.0,
            "highPrice": 202.0,
            "lowPrice": 199.5,
            "closePrice": 201.0,
            "volume": 1000,
        },
        {
            "timestamp": "2026-12-19T02:00:00+09:00",  # ET 2026-12-18 12:00
            "openPrice": 201.0,
            "highPrice": 203.0,
            "lowPrice": 200.5,
            "closePrice": 202.5,
            "volume": 1200,
        },
    ]

    monkeypatch.setattr(
        toss_api,
        "get_candles",
        lambda code, interval="1m", count=200, before=None: {"candles": candles, "nextBefore": None},
    )

    df = api_toss._toss_chart_data("AAPL", period_type="intraday", is_overseas=True)

    assert len(df) == 2
    assert not df["date"].isna().any()
    assert list(df["close"]) == [201.0, 202.5]


# =========================================================================
# 10. api/charts.py ^TNX yfinance fallback (vs ^US02Y) & sys.stderr immutability
# =========================================================================
def test_get_chart_data_tnx_falls_back_to_yfinance_but_us02y_does_not(monkeypatch):
    monkeypatch.setattr(analysis, "get_us_treasury_spot_data", lambda *a, **k: pd.DataFrame())

    yf_calls = []
    today = pd.Timestamp.now().normalize()
    fake_yf_df = pd.DataFrame(
        {
            "Open": [4.20, 4.25],
            "High": [4.30, 4.32],
            "Low": [4.18, 4.21],
            "Close": [4.25, 4.30],
            "Volume": [0, 0],
        },
        index=pd.DatetimeIndex([today - pd.Timedelta(days=1), today], name="Date"),
    )

    def fake_fetch_yf(code, period="2y", **kwargs):
        yf_calls.append(code)
        return fake_yf_df.copy()

    monkeypatch.setattr(api, "fetch_yfinance_data", fake_fetch_yf)
    monkeypatch.setattr(
        api,
        "_get_cached_chart",
        lambda code, is_overseas, is_index=False, fetch_func=None, realtime_overlay=True: fetch_func(),
    )

    df_tnx = api_charts.get_chart_data("^TNX", True, "daily")
    assert not df_tnx.empty
    assert yf_calls == ["^TNX"]

    df_us02y = api_charts.get_chart_data("^US02Y", True, "daily")
    assert df_us02y.empty
    assert yf_calls == ["^TNX"]


def test_get_stock_name_by_code_never_mutates_sys_stderr(monkeypatch):
    monkeypatch.setattr(config.session, "is_toss", False)
    monkeypatch.setattr(api_charts, "_has_module", lambda name: False)
    monkeypatch.delitem(sys.modules, "tradingview_screener", raising=False)

    orig_stderr = sys.stderr
    seen_stderr = []

    def fake_yf_ticker_call(code, fn):
        seen_stderr.append(sys.stderr)
        return {"longName": "Apple Inc."}

    monkeypatch.setattr(api, "yf_ticker_call", fake_yf_ticker_call)

    name = api_charts.get_stock_name_by_code("AAPL", is_overseas=True)

    assert name == "Apple Inc."
    assert seen_stderr == [orig_stderr]
    assert sys.stderr is orig_stderr


# =========================================================================
# 11. modules/db_manager.py _mask_account_for_log('PAPER-') == 'PAPER'
# =========================================================================
def test_mask_account_for_log_paper_trailing_dash():
    from core.session import _mask_account

    assert db_manager._mask_account_for_log("PAPER-") == "PAPER"
    assert db_manager._mask_account_for_log("PAPER") == "PAPER"
    assert db_manager._mask_account_for_log(" PAPER- ") == "PAPER"
    assert db_manager._mask_account_for_log("12345678-01") == _mask_account("12345678-01")
    assert db_manager._mask_account_for_log("12345678-01") == "******78-01"
