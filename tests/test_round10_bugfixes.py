"""Round 10 회귀 가드.

1. heartbeat._send_telegram: 예외·오류 응답 문구에서 텔레그램 봇 토큰 가림
2. brokers.realtime: stop_feed 초기화 및 모드 전환 시 낡은 피드 싱글톤 교체
3. api.indices: 지수 일봉 페이지 조회 NETERR 2회 재시도 및 소진 시 partial 표기
4. api.http: 최종 실패 로그에 [TR ...] 표기
5. api.account: 해외 잔고 EGW00201 재시도 시 retries 인자 유지
6. modules.telegram_bot: 죽은 폴링 스레드 재시작 허용 및 폴링 오류 토큰 마스킹
7. modules.auto_trade.common: get_mystock_log_tail 민감정보 마스킹 및 끝줄만 읽기
8. modules.db_manager: update_trade cost_amt 단독 갱신 시 매매일지 outbox 재큐잉
"""
import logging
import os
import threading
from unittest.mock import MagicMock, patch

import pytest
import requests

import api
import config
from api import http as api_http
from brokers import realtime
from modules import db_manager, heartbeat, telegram_bot
from modules.auto_trade import common as at_common


class TestHeartbeatTokenMasking:
    def test_masks_token_in_connection_error(self, monkeypatch):
        fake_token = "111222:TEST_BOT_SECRET_TOKEN"
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", fake_token)
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")
        exc = requests.exceptions.ConnectionError(
            f"HTTPSConnectionPool: Max retries exceeded with url: /bot{fake_token}/sendMessage"
        )
        with patch.object(requests, "post", side_effect=exc):
            ok, err = heartbeat._send_telegram("ping")
        assert ok is False
        assert fake_token not in err
        assert "/bot***" in err

    def test_masks_token_in_non_200_response(self, monkeypatch):
        fake_token = "111222:TEST_RESP_SECRET_TOKEN"
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", fake_token)
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")
        resp = MagicMock(status_code=500, text=f"upstream error at /bot{fake_token}/sendMessage")
        with patch.object(requests, "post", return_value=resp):
            ok, err = heartbeat._send_telegram("ping")
        assert ok is False
        assert fake_token not in err
        assert "HTTP 500" in err

    def test_masks_token_spanning_200_char_truncation_boundary(self, monkeypatch):
        fake_token = "111222:" + ("S" * 33)  # len == 40, spans 190..230
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", fake_token)
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")

        resp_raw = MagicMock(status_code=500, text=("x" * 190) + fake_token + " tail")
        with patch.object(requests, "post", return_value=resp_raw):
            ok, err = heartbeat._send_telegram("ping")
        assert ok is False
        assert "111222:SSS" not in err
        assert "***" in err

        resp_url = MagicMock(status_code=500, text=("x" * 186) + f"/bot{fake_token}/sendMessage")
        with patch.object(requests, "post", return_value=resp_url):
            ok, err = heartbeat._send_telegram("ping")
        assert ok is False
        assert "111222:SSS" not in err
        assert "/bot***" in err


class TestRealtimeFeedModeSwitch:
    def test_stop_feed_clears_singleton_and_mode_switch_replaces_feed(self, monkeypatch):
        realtime._feed = None
        monkeypatch.setattr(config.session, "is_toss", False)
        monkeypatch.setattr(config.session, "is_paper", False)
        f1 = realtime.get_feed()
        assert isinstance(f1, realtime.KisRealtimeFeed)

        realtime.stop_feed()
        assert realtime._feed is None

        # 모드 전환: KIS -> 토스 가상투자(TossPollingFeed) -> 토스 실전(TossWsFeed)
        monkeypatch.setattr(config.session, "is_toss", True)
        monkeypatch.setattr(config.session, "is_paper", True)
        f2 = realtime.get_feed()
        assert isinstance(f2, realtime.TossPollingFeed)

        stopped = []
        monkeypatch.setattr(f2, "stop", lambda: stopped.append(True))
        monkeypatch.setattr(config.session, "is_paper", False)
        f3 = realtime.get_feed()
        assert isinstance(f3, realtime.TossWsFeed)
        assert stopped == [True]

        realtime.stop_feed()
        assert realtime._feed is None

    def test_mode_switch_logs_old_feed_stop_exception(self, monkeypatch, caplog):
        realtime._feed = None
        monkeypatch.setattr(config.session, "is_toss", True)
        monkeypatch.setattr(config.session, "is_paper", True)
        old_feed = realtime.get_feed()
        assert isinstance(old_feed, realtime.TossPollingFeed)

        def boom():
            raise RuntimeError("stop boom CANO=12345678")

        monkeypatch.setattr(old_feed, "stop", boom)
        monkeypatch.setattr(config.session, "is_paper", False)
        with caplog.at_level(logging.WARNING, logger="hts"):
            new_feed = realtime.get_feed()
        assert isinstance(new_feed, realtime.TossWsFeed)
        assert any(
            r.levelno >= logging.WARNING and "stop boom" in r.message and "1234" not in r.message
            for r in caplog.records
        )
        realtime.stop_feed()
        assert realtime._feed is None


@pytest.mark.real_index_chart
class TestIndexPaginationNeterrRetry:
    def test_recovers_from_single_neterr_between_pages(self, monkeypatch):
        monkeypatch.setattr(config.session, "is_toss", False)
        monkeypatch.setattr(api.indices.time, "sleep", lambda _s: None)
        monkeypatch.setattr(api, "_before_krx_regular_open", lambda: False)

        # 2페이지 합쳐 200봉: 1페이지 성공 → 2페이지 1회 NETERR → 재시도 성공 → 3페이지 빈 목록
        p1 = [
            {
                "stck_bsop_date": f"20260{(i // 28) + 3}{(i % 28) + 1:02d}",
                "bstp_nmix_prpr": "2500", "bstp_nmix_oprc": "2490",
                "bstp_nmix_hgpr": "2510", "bstp_nmix_lwpr": "2480", "acml_vol": "1000",
            }
            for i in range(100, 0, -1)
        ]
        p2 = [
            {
                "stck_bsop_date": f"20250{(i // 28) + 3}{(i % 28) + 1:02d}",
                "bstp_nmix_prpr": "2400", "bstp_nmix_oprc": "2390",
                "bstp_nmix_hgpr": "2410", "bstp_nmix_lwpr": "2380", "acml_vol": "1000",
            }
            for i in range(100, 0, -1)
        ]
        responses = iter([
            {"rt_cd": "0", "output2": p1},
            {"rt_cd": "1", "msg_cd": "NETERR", "msg1": "RemoteDisconnected"},
            {"rt_cd": "0", "output2": p2},
            {"rt_cd": "0", "output2": []},
        ])
        calls = []

        def fake_call_api(*args, **kwargs):
            calls.append(kwargs.get("params", {}).get("FID_INPUT_DATE_2"))
            return next(responses)

        monkeypatch.setattr(api, "call_api", fake_call_api)
        monkeypatch.setattr(api, "_get_cached_chart", lambda _c, is_overseas, is_index, fetch_func: fetch_func())

        df = api.indices.get_domestic_index_chart("0001")
        assert len(df) == len({r["stck_bsop_date"] for r in p1 + p2})
        assert not df.attrs.get("partial")
        assert calls[1] == calls[2]  # NETERR 뒤 같은 날짜 구간을 재시도

    def test_marks_partial_after_two_neterr_retries_exhausted(self, monkeypatch):
        monkeypatch.setattr(config.session, "is_toss", False)
        monkeypatch.setattr(api.indices.time, "sleep", lambda _s: None)
        monkeypatch.setattr(api, "_before_krx_regular_open", lambda: False)

        p1 = [
            {
                "stck_bsop_date": f"202604{d:02d}",
                "bstp_nmix_prpr": "2500", "bstp_nmix_oprc": "2490",
                "bstp_nmix_hgpr": "2510", "bstp_nmix_lwpr": "2480", "acml_vol": "1000",
            }
            for d in range(20, 10, -1)
        ]
        responses = iter([
            {"rt_cd": "0", "output2": p1},
            {"rt_cd": "1", "msg_cd": "NETERR", "msg1": "drop 1"},
            {"rt_cd": "1", "msg_cd": "NETERR", "msg1": "drop 2"},
            {"rt_cd": "1", "msg_cd": "NETERR", "msg1": "drop 3"},
        ])
        calls = []

        def fake_call_api(*args, **kwargs):
            calls.append(1)
            return next(responses)

        monkeypatch.setattr(api, "call_api", fake_call_api)
        monkeypatch.setattr(api, "_get_cached_chart", lambda _c, is_overseas, is_index, fetch_func: fetch_func())

        df = api.indices.get_domestic_index_chart("0001")
        assert len(calls) == 4  # 1페이지 + 2페이지(초기 1 + 재시도 2)
        assert df.attrs.get("partial") is True


class TestHttpFinalFailureLogsTrId:
    def test_final_failure_log_includes_tr_id(self, monkeypatch, caplog):
        sess = api_http.ThrottledSession()
        monkeypatch.setattr(api_http.time, "sleep", lambda _s: None)
        monkeypatch.setattr(
            requests.Session, "request",
            lambda self, *a, **kw: (_ for _ in ()).throw(requests.exceptions.ConnectionError("boom")),
        )
        with caplog.at_level(logging.ERROR, logger="api"):
            with pytest.raises(requests.exceptions.ConnectionError):
                sess.request(
                    "GET", "https://example.invalid/test",
                    headers={"tr_id": "FHKUP03500100"}, retries=0,
                )
        assert any("API 요청 최종 실패" in r.message and "[TR FHKUP03500100]" in r.message for r in caplog.records)


class TestOverseasBalanceRetryPropagation:
    def test_egw00201_retry_preserves_retries_argument(self, monkeypatch):
        monkeypatch.setattr(config.session, "is_paper", False)
        monkeypatch.setattr(config.session, "is_toss", False)
        monkeypatch.setattr(api, "_prepare_account_params", lambda c, a: ("12345678", "01"))
        monkeypatch.setattr(api.account.time, "sleep", lambda _s: None)

        seen_retries = []

        def fake_call_api(url, market, cat, action, params=None, retries=None, **kw):
            seen_retries.append((params["OVRS_EXCG_CD"], retries))
            if params["OVRS_EXCG_CD"] == "NASD" and len(seen_retries) == 1:
                return {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "rate limit"}
            return {"rt_cd": "0", "output1": []}

        monkeypatch.setattr(api, "call_api", fake_call_api)
        res = api.get_overseas_balance(retries=0)
        assert res == []
        assert seen_retries[0] == ("NASD", 0)
        assert seen_retries[1] == ("NASD", 0)


class TestTelegramBotRestartAndMasking:
    def test_start_restarts_when_thread_dead(self, monkeypatch):
        cmd = object.__new__(telegram_bot.TelegramCommander)
        cmd.bot_token = "111:FAKE"
        cmd.is_running = True
        dead_thread = MagicMock()
        dead_thread.is_alive.return_value = False
        cmd.thread = dead_thread
        cmd._get_default_keyboard = lambda: None

        started = []

        class DummyThread:
            def __init__(self, target=None, daemon=None, name=None):
                self.target = target

            def start(self):
                started.append(True)

            def is_alive(self):
                return True

        monkeypatch.setattr(config, "ENABLE_TELEGRAM", True)
        monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "12345")
        monkeypatch.setattr(telegram_bot.threading, "Thread", DummyThread)
        monkeypatch.setattr(telegram_bot, "SystemScheduler", lambda: MagicMock())
        monkeypatch.setattr(api, "send_telegram_message", lambda *a, **kw: None)

        cmd.start()
        assert started == [True]


class TestLogTailMasking:
    def test_get_mystock_log_tail_masks_secrets_and_limits_lines(self, tmp_path, monkeypatch):
        log_file = tmp_path / "mystock.log"
        log_file.write_text(
            "line1\n"
            "line2 https://api.telegram.org/bot123456:SECRET_TAIL_TOKEN/getUpdates\n"
            "line3 ok\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
        tail = at_common.get_mystock_log_tail(lines=2)
        assert "line1" not in tail
        assert "SECRET_TAIL_TOKEN" not in tail
        assert "line3 ok" in tail


class TestDbRollbackAndRequeue:
    def test_insert_trade_rollback_prevents_duplicate_on_locked_commit(self, tmp_path, monkeypatch):
        import sqlite3
        db_file = tmp_path / "r10_lock.db"
        monkeypatch.setattr(config, "DB_FILE_PATH", str(db_file))
        monkeypatch.setattr(db_manager.time, "sleep", lambda _s: None)
        db = db_manager.DBManager()
        try:
            real_conn = db._get_conn()
            attempts = {"n": 0}

            class FlakyConn:
                def __getattr__(self, name):
                    return getattr(real_conn, name)

                def commit(self):
                    attempts["n"] += 1
                    if attempts["n"] == 1:
                        raise sqlite3.OperationalError("database is locked")
                    return real_conn.commit()

            monkeypatch.setattr(db, "_get_conn", lambda: FlakyConn())
            ok = db.insert_trade(
                "매수", "005930", "삼성전자", 1, "70000", "OD_LOCK_1",
                order_status="체결", custom_time="2026-12-23 10:00:00",
            )
            assert ok is True
            cnt = real_conn.execute("SELECT COUNT(*) FROM trades WHERE odno='OD_LOCK_1'").fetchone()[0]
            assert cnt == 1
        finally:
            db.close_all_connections()

    def test_update_trade_status_transition_requeues_new_status(self, tmp_path, monkeypatch):
        db_file = tmp_path / "r10_requeue.db"
        monkeypatch.setattr(config, "DB_FILE_PATH", str(db_file))
        db = db_manager.DBManager()
        try:
            db.insert_trade(
                "매도", "005930", "삼성전자", 1, "70000", "OD_R10_1",
                order_status="접수", custom_time="2026-12-23 10:00:00",
                profit_amt=1000, profit_rate=1.5, buy_price=69000,
            )
            called = []
            monkeypatch.setattr(
                db, "_requeue_journal_after_update",
                lambda cur, odno, ws, on_date: called.append((odno, ws, on_date)),
            )
            ok = db.update_trade(
                "OD_R10_1", price="70500", order_status="체결",
                where_status="접수", on_date="2026-12-23",
            )
            assert ok is True
            assert called == [("OD_R10_1", "체결", "2026-12-23")]
        finally:
            db.close_all_connections()

    def test_update_trade_cost_amt_only_requeues_outbox(self, tmp_path, monkeypatch):
        db_file = tmp_path / "r10_cost.db"
        monkeypatch.setattr(config, "DB_FILE_PATH", str(db_file))
        db = db_manager.DBManager()
        try:
            db.insert_trade(
                "매도", "005930", "삼성전자", 1, "70000", "OD_COST_1",
                order_status="체결", custom_time="2026-12-23 10:00:00",
                profit_amt=1000, profit_rate=1.5, buy_price=69000, cost_amt=0.0,
            )
            called = []
            monkeypatch.setattr(
                db, "_requeue_journal_after_update",
                lambda cur, odno, ws, on_date: called.append((odno, ws, on_date)),
            )
            ok = db.update_trade(
                "OD_COST_1", cost_amt=50.0, where_status="체결", on_date="2026-12-23",
            )
            assert ok is True
            assert called == [("OD_COST_1", "체결", "2026-12-23")]
            saved = db._get_conn().execute(
                "SELECT cost_amt FROM trades WHERE odno='OD_COST_1'"
            ).fetchone()[0]
            assert saved == pytest.approx(50.0)

            # 상태만 바꾸는 갱신(5개 체결 필드 모두 None)은 재큐잉하지 않는다
            called.clear()
            ok = db.update_trade(
                "OD_COST_1", order_status="체결", where_status="체결", on_date="2026-12-23",
            )
            assert ok is True
            assert called == []
        finally:
            db.close_all_connections()

    def test_insert_and_update_trade_no_unbound_local_when_get_conn_fails(self, tmp_path, monkeypatch):
        import sqlite3
        import sys

        db_file = tmp_path / "r10_conn_fail.db"
        monkeypatch.setattr(config, "DB_FILE_PATH", str(db_file))
        monkeypatch.setattr(db_manager.time, "sleep", lambda _s: None)
        db = db_manager.DBManager()
        try:
            for exc_cls in (sqlite3.OperationalError, RuntimeError):
                monkeypatch.setattr(
                    db, "_get_conn",
                    lambda ec=exc_cls: (_ for _ in ()).throw(ec("conn failed")),
                )
                unbound = []

                def tracer(frame, event, arg):
                    if event == "exception" and issubclass(arg[0], UnboundLocalError):
                        unbound.append(f"{frame.f_code.co_name}: {arg[1]}")
                    return tracer

                sys.settrace(tracer)
                try:
                    assert db.insert_trade("매수", "005930", "삼성전자", 1, "70000", "OD_FAIL") is False
                    assert db.update_trade("OD_FAIL", price="70500", on_date="2026-12-23") is False
                finally:
                    sys.settrace(None)
                assert unbound == [], f"{exc_cls.__name__} raised {unbound}"
        finally:
            db.close_all_connections()


class TestOrphanSettlementGuards:
    def test_empty_rmn_qty_is_unknown_not_settled(self, monkeypatch):
        from modules.auto_trade.engine import OrderManager
        om = OrderManager(MagicMock())
        monkeypatch.setattr(
            api, "get_today_history",
            lambda: {"rt_cd": "0", "output1": [{"odno": "12345", "rmn_qty": ""}]},
        )
        assert om._order_settled_at_exchange("12345") is None

    def test_release_settled_orphan_runs_full_sell_cleanup_on_fill(self, monkeypatch):
        from modules.auto_trade.engine import OrderManager
        trader = MagicMock()
        trader._lock = threading.RLock()
        trader.half_tp_cache = {"005930"}
        trader.trailing_stop_cache = {"005930": 99999}
        om = OrderManager(trader)
        om.pending_orders = {"005930": {"12345": {"status": "ORDER_SENT"}}}
        om.sell_cleanup_odnos = {"12345": "005930"}
        monkeypatch.setattr(
            api, "get_today_history",
            lambda: {"rt_cd": "0", "output1": [{"odno": "12345", "rmn_qty": "0", "ord_qty": "10", "tot_ccld_qty": "10"}]},
        )
        cleaned = []
        monkeypatch.setattr(om, "_cleanup_full_sell", lambda c: cleaned.append(c))
        assert om._release_settled_orphan("005930", "12345") is True
        assert cleaned == ["005930"]


class TestLifecycleConclusionRestartAndSnapshot:
    def test_start_restarts_conclusion_monitor_and_snapshots_initial_holdings(self, monkeypatch):
        from modules.auto_trade.trader import AutoTrader
        import modules.auto_trade as at_pkg

        trader = object.__new__(AutoTrader)
        trader._lifecycle_lock = threading.RLock()
        trader._lock = threading.RLock()
        trader.is_running = False
        trader.initialized = True
        trader.initial_asset = 10_000_000
        trader.initial_holdings = [{"pdno": "005930", "prdt_name": "삼성전자", "hldg_qty": "1",
                                    "prpr": "70000", "pchs_avg_pric": "69000", "evlu_amt": "70000",
                                    "evlu_pfls_amt": "1000", "evlu_pfls_rt": "1.45"}]
        trader.initial_summary = [{"prvs_rcdl_excc_amt": "5000000", "scts_evlu_amt": "70000",
                                   "evlu_pfls_smtl_amt": "1000", "pchs_amt_smtl": "69000"}]
        trader.buy_halted = False
        trader.log = lambda *_a, **_kw: None
        trader.is_market_open = lambda: True
        trader._acquire_instance_lock = lambda: True
        trader._check_db_health = lambda: True
        trader._get_holdings_message = lambda h: f"HOLDINGS:{len(h)}"

        cm_started = []
        cm_mock = MagicMock()
        cm_mock.start.side_effect = lambda: cm_started.append(True)
        monkeypatch.setattr(at_pkg, "ConclusionMonitor", lambda: cm_mock)
        monkeypatch.setattr(config.session, "is_paper", True)
        monkeypatch.setattr(config.session, "is_toss", False)

        # _run_loop 가 스레드 시작 즉시 initial_holdings/summary 를 비우는 경합을 재현
        def racy_loop():
            trader.initial_holdings = None
            trader.initial_summary = None

        trader._run_loop = racy_loop
        sent = []
        monkeypatch.setattr(api, "send_telegram_message", lambda msg, **kw: sent.append(msg))

        real_thread = threading.Thread

        class SyncThread:
            def __new__(cls, target=None, args=(), kwargs=None, daemon=None, name=None):
                if name != "AutoTrader":
                    return real_thread(target=target, args=args, kwargs=kwargs or {}, daemon=daemon, name=name)
                inst = super().__new__(cls)
                inst._target = target
                inst._args = args
                inst._kwargs = kwargs or {}
                return inst

            def start(self):
                if self._target:
                    self._target(*self._args, **self._kwargs)

            def is_alive(self):
                return False

        monkeypatch.setattr("modules.auto_trade.lifecycle.threading.Thread", SyncThread)
        trader._start_unlocked(interactive=False)
        assert cm_started == [True]
        assert any("5,000,000원" in m and "삼성전자" in m for m in sent)


class TestPositiveStopLossGuard:
    def test_execute_buy_orders_skips_positive_stop_loss_rule(self, monkeypatch):
        from modules.auto_trade.trader import AutoTrader
        trader = object.__new__(AutoTrader)
        trader._lock = threading.RLock()
        trader.is_running = True
        trader.portfolio_heat_amt = 0.0
        trader.trade_records = []
        trader.trailing_stop_cache = {}
        trader.half_tp_cache = set()
        logs = []
        trader.log = lambda msg: logs.append(msg)
        trader.order_manager = MagicMock()
        trader.order_manager.is_pending.return_value = False
        trader.risk_manager = MagicMock()
        trader.risk_manager.portfolio_risk_budget_left.return_value = 0.0

        monkeypatch.setattr(config, "SELL_STRATEGY", {
            **config.SELL_STRATEGY,
            "USE_ATR_STOP": False,
            "STOP_LOSS_RATE": 5.0,
        })
        cand = {
            "code": "005930", "name": "삼성전자", "price": 70000, "score": 8.0,
            "atr": 0.0, "ind": {}, "reason": "조건 만족", "group": "stocks_kr",
            "price_is_realtime": True,
        }
        trader._execute_buy_orders(
            [cand], avail_cash=5_000_000, invest_ratio=0.25,
            current_holdings_count=0, max_holdings=4,
        )
        assert not trader.order_manager.send_order.called
        assert any("손절 기준 없음" in m for m in logs)

    @pytest.mark.parametrize("bad_sl", [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 5.0])
    def test_execute_buy_orders_blocks_non_finite_zero_and_positive_sl(self, monkeypatch, bad_sl):
        from modules.auto_trade.trader import AutoTrader
        trader = object.__new__(AutoTrader)
        trader._lock = threading.RLock()
        trader.is_running = True
        trader.portfolio_heat_amt = 0.0
        trader.trade_records = []
        trader.trailing_stop_cache = {}
        trader.half_tp_cache = set()
        logs = []
        trader.log = lambda msg: logs.append(msg)
        trader.order_manager = MagicMock()
        trader.order_manager.is_pending.return_value = False
        trader.risk_manager = MagicMock()
        trader.risk_manager.portfolio_risk_budget_left.return_value = 0.0

        monkeypatch.setattr(config, "SELL_STRATEGY", {
            **config.SELL_STRATEGY,
            "USE_ATR_STOP": False,
            "STOP_LOSS_RATE": bad_sl,
        })
        cand = {
            "code": "005930", "name": "삼성전자", "price": 70000, "score": 8.0,
            "atr": 0.0, "ind": {}, "reason": "조건 만족", "group": "stocks_kr",
            "price_is_realtime": True,
        }
        trader._execute_buy_orders(
            [cand], avail_cash=5_000_000, invest_ratio=0.25,
            current_holdings_count=0, max_holdings=4,
        )
        assert not trader.order_manager.send_order.called
        assert any("손절 기준 없음" in m for m in logs)


class TestNullReasonAndPositionAndHistory:
    def test_performance_and_stats_handle_none_reason(self):
        from modules.auto_trade import performance
        trades = [
            {"type": "buy", "code": "005930", "name": "삼성전자", "qty": 1, "price": 70000,
             "time": "2026-12-23 09:30:00", "order_status": "체결", "reason": None},
            {"type": "sell", "code": "005930", "name": "삼성전자", "qty": 1, "price": 71000,
             "time": "2026-12-23 10:30:00", "order_status": "체결", "reason": None,
             "profit_amt": 1000, "profit_rate": 1.43},
        ]
        stats = performance.calculate_statistics(trades)
        assert stats["sell_count"] == 1

        cmd = object.__new__(telegram_bot.TelegramCommander)
        cmd._get_refined_trades_cached = lambda target_account=None: list(trades)
        msg = cmd._get_stock_stats_message()
        assert "삼성전자" in msg

    def test_cmd_position_handles_zero_buy_price(self, monkeypatch):
        from modules import account
        cmd = object.__new__(telegram_bot.TelegramCommander)
        monkeypatch.setattr(account, "load_manual_positions", lambda: [
            {"code": "005930", "name": "삼성전자", "is_overseas": False, "buy_price": 0, "qty": 1}
        ])
        monkeypatch.setattr(account, "_analyze_manual_positions", lambda priced: {})
        monkeypatch.setattr(api, "get_current_price", lambda c, o: 70000)
        msg = cmd._cmd_position([])
        assert "오류 발생" not in msg

    def test_trade_history_scopes_account_and_handles_null_fields(self, monkeypatch):
        cmd = object.__new__(telegram_bot.TelegramCommander)
        monkeypatch.setattr(config.session, "auto_cano", "12345678")
        monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01")
        seen_accounts = []

        def fake_refined(target_account=None):
            seen_accounts.append(target_account)
            return [
                {"type": "sell", "type_full": "매도(자동)", "code": "005930", "name": "삼성전자",
                 "qty": "1", "price": "", "time": "2026-12-23 10:00:00",
                 "order_status": "체결", "profit_amt": 1000, "profit_rate": None},
            ]

        cmd._get_refined_trades_cached = fake_refined
        monkeypatch.setattr(telegram_bot.auto_trade, "get_restricted_stocks", lambda: set())
        monkeypatch.setattr(db_manager.db, "get_all_stock_strategies", lambda: [])
        msg = cmd._get_trade_history(days=None)
        assert seen_accounts == ["12345678-01"]
        assert "삼성전자" in msg

    @pytest.mark.parametrize(
        "auto_cano,auto_acnt,cano,acnt",
        [
            ("12345678", None, "", "01"),
            ("12345678", "", "", "01"),
            ("", "01", "87654321", None),
            ("", "01", "87654321", ""),
            ("", "", "", ""),
            ("   ", "01", "", ""),
        ],
    )
    def test_trade_history_guards_empty_or_none_acnt(self, monkeypatch, auto_cano, auto_acnt, cano, acnt):
        cmd = object.__new__(telegram_bot.TelegramCommander)
        monkeypatch.setattr(config.session, "is_toss", False)
        monkeypatch.setattr(config.session, "is_paper", False)
        monkeypatch.setattr(config.session, "auto_cano", auto_cano)
        monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", auto_acnt)
        monkeypatch.setattr(config.session, "cano", cano)
        monkeypatch.setattr(config.session, "acnt_prdt_cd", acnt)
        seen_accounts = []

        def fake_refined(target_account=None):
            seen_accounts.append(target_account)
            return []

        cmd._get_refined_trades_cached = fake_refined
        msg = cmd._get_trade_history(days=None)
        assert seen_accounts == []
        assert "거래 내역이 없습니다" in msg

    @pytest.mark.parametrize(
        "is_toss,is_paper,cano,expected",
        [
            (True, False, "TOSS1234", "TOSS1234-"),
            (False, True, "PAPER", "PAPER-"),
        ],
    )
    def test_trade_history_scopes_no_acnt_modes_with_trailing_hyphen(self, monkeypatch, is_toss, is_paper, cano, expected):
        cmd = object.__new__(telegram_bot.TelegramCommander)
        monkeypatch.setattr(config.session, "is_toss", is_toss)
        monkeypatch.setattr(config.session, "is_paper", is_paper)
        monkeypatch.setattr(config.session, "auto_cano", cano)
        monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "")
        monkeypatch.setattr(config.session, "cano", cano)
        monkeypatch.setattr(config.session, "acnt_prdt_cd", "")
        seen_accounts = []

        def fake_refined(target_account=None):
            seen_accounts.append(target_account)
            return []

        cmd._get_refined_trades_cached = fake_refined
        cmd._get_trade_history(days=None)
        assert seen_accounts == [expected]

    def test_secret_masking_handles_percent_encoded_and_bare_bot_tokens(self, tmp_path, monkeypatch):
        from modules.telegram_notify import _redact_telegram_secrets

        raw_token = "123456:SECRET_TOKEN_XYZ"
        enc_upper = "123456%3ASECRET_TOKEN_XYZ"
        enc_lower = "123456%3asecret_token_xyz"
        monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", raw_token)

        masked_cfg = config.mask_sensitive(f"https://api.telegram.org/bot{enc_upper}/getUpdates /both /bottom")
        assert "SECRET_TOKEN_XYZ" not in masked_cfg
        assert "/both" in masked_cfg and "/bottom" in masked_cfg

        assert "SECRET_TOKEN_XYZ" not in heartbeat._mask_telegram_error(f"echo {enc_upper}", token=raw_token)
        assert "secret_token_xyz" not in heartbeat._mask_telegram_error(f"echo {enc_lower}", token=raw_token)
        assert "SECRET_TOKEN_XYZ" not in _redact_telegram_secrets(f"echo {enc_upper}")
        assert "secret_token_xyz" not in _redact_telegram_secrets(f"echo {enc_lower}")

        log_file = tmp_path / "mystock.log"
        log_file.write_text(f"bare {raw_token}\nenc /bot{enc_upper}/sendMessage\n", encoding="utf-8")
        monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
        tail = at_common.get_mystock_log_tail(lines=999999)
        assert "SECRET_TOKEN_XYZ" not in tail


class TestWebDashboardAndSchedulerFixes:
    def test_web_dashboard_clears_server_after_max_restarts(self, monkeypatch):
        from modules import web_dashboard
        fake_srv = MagicMock()
        fake_srv.serve_forever.side_effect = OSError("boom")
        monkeypatch.setattr(web_dashboard, "_server", fake_srv)
        monkeypatch.setattr(web_dashboard, "_server_thread", MagicMock())
        monkeypatch.setattr(web_dashboard, "_stopping", False)
        monkeypatch.setattr(web_dashboard, "_restarts", web_dashboard.MAX_SERVER_RESTARTS)

        web_dashboard._serve_forever(fake_srv, threading.Event())
        assert web_dashboard.is_web_server_running() is False
        assert fake_srv.server_close.called is True

    def test_scheduler_heartbeat_noop_when_stopped_and_bad_briefing_time(self, monkeypatch, caplog):
        from modules import scheduler
        sched = object.__new__(scheduler.SystemScheduler)
        sched.is_running = False
        sched.last_heartbeat_time = 0.0
        beat_called = []
        monkeypatch.setattr(heartbeat, "beat", lambda **kw: beat_called.append(True))
        sched._check_heartbeat()
        assert beat_called == []

        monkeypatch.setattr(config, "AUTO_MORNING_BRIEFING_TIME", "INVALID")
        sched.last_briefing_date = None
        sched._last_briefing_attempt = None
        # 잘못된 시각 문자열이어도 ERROR 로깅 없이 WARNING 후 기본 0830 으로 폴백해야 한다
        with caplog.at_level(logging.WARNING, logger="modules.scheduler"):
            sched._check_morning_briefing()
        assert any(
            r.levelno == logging.WARNING and "AUTO_MORNING_BRIEFING_TIME" in r.message and "0830" in r.message
            for r in caplog.records
        )
        assert not any(r.levelno >= logging.ERROR for r in caplog.records)
