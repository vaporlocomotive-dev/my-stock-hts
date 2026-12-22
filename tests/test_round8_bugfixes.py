"""Round 8 regression tests — journal outbox/auth/pagination and paper ledger atomicity.

1. journal_sync: 401/403 on batch or PATCH is an auth/permission failure, not a
   per-item rejection. It must not dead-letter valid fills after _MAX_REJECTS.
2. journal_sync.backfill_once: recovers every missing local fill even when the
   backlog is larger than one _BACKFILL_MAX_ROWS page (keyset pagination).
3. paper_broker.init_tables: opening a new paper account is atomic — a failed cash
   write must not leave seed committed without cash.
4. paper_broker fault-model stage execution: ledger fill and paper_orders state
   update commit atomically; an order-update failure must not double-book.
"""
import sqlite3
from datetime import datetime, timedelta

import pytest

import api
import config
from modules import db_manager, journal_sync, paper_broker


# ---------------------------------------------------------------------------
# journal_sync helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def journal_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DB_FILE_PATH', str(tmp_path / 'journal8.db'))
    monkeypatch.setattr(config, 'JOURNAL_API_URL', 'http://journal.test', raising=False)
    monkeypatch.setattr(config, 'JOURNAL_API_KEY', 'skm_test', raising=False)
    monkeypatch.setattr(config, 'JOURNAL_SOURCE', 'my-stock-hts', raising=False)
    monkeypatch.setattr(config.settings, 'JOURNAL_SYNC_USE', True)
    monkeypatch.setattr(config.session, 'cano', '12345678')
    monkeypatch.setattr(config.session, 'acnt_prdt_cd', '01')
    monkeypatch.setattr(config.session, 'is_paper', False, raising=False)

    manager = db_manager.DBManager()
    from modules import db_manager as db_manager_module
    from core import context
    monkeypatch.setattr(db_manager_module, 'db', manager)
    monkeypatch.setattr(context.trade_context, 'use_auto_account', False, raising=False)
    yield manager
    try:
        manager.close_all_connections()
    except Exception:
        pass


def _outbox(manager):
    return [dict(r) for r in manager._get_conn().execute(
        "SELECT * FROM journal_outbox ORDER BY id").fetchall()]


def _insert_fill(manager, **kw):
    args = dict(type_str='매수(AUTO)', code='005930', name='삼성전자', qty=10,
                price=70000, odno='0000012345', order_status='체결',
                custom_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    args.update(kw)
    manager.insert_trade(**args)


class _Res:
    def __init__(self, status):
        self.status_code = status
        self.text = f'auth error {status}'
        self.headers = {}


# ---------------------------------------------------------------------------
# 1. 401/403 must not dead-letter fills (batch + PATCH correction)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('status', [401, 403])
def test_journal_batch_auth_failure_keeps_rows_for_retry(journal_db, monkeypatch, status):
    _insert_fill(journal_db)
    monkeypatch.setattr(journal_sync, '_request', lambda *a, **k: _Res(status))

    for _ in range(journal_sync._MAX_REJECTS):
        conn = journal_db._get_conn()
        conn.execute("UPDATE journal_outbox SET last_attempt_at=NULL")
        conn.commit()
        journal_sync.flush_once()

    row = _outbox(journal_db)[0]
    assert row['dead_at'] is None, "401/403 is not a payload rejection"
    assert row['reject_count'] == 0
    assert journal_sync.pending_count() == 1
    assert str(status) in (row['last_error'] or '')


@pytest.mark.parametrize('status', [401, 403])
def test_journal_patch_auth_failure_keeps_correction_for_retry(journal_db, monkeypatch, status):
    _insert_fill(journal_db, odno='0000012346')
    conn = journal_db._get_conn()
    conn.execute("UPDATE journal_outbox SET synced_at=NULL, remote_id='9001', needs_patch=1")
    conn.commit()
    monkeypatch.setattr(journal_sync, '_request', lambda *a, **k: _Res(status))

    for _ in range(journal_sync._MAX_REJECTS):
        conn.execute("UPDATE journal_outbox SET last_attempt_at=NULL")
        conn.commit()
        journal_sync.flush_once()

    row = _outbox(journal_db)[0]
    assert row['dead_at'] is None, "PATCH 401/403 must remain retryable"
    assert row['reject_count'] == 0
    assert journal_sync.pending_count() == 1


# ---------------------------------------------------------------------------
# 2. backfill pagination recovers > _BACKFILL_MAX_ROWS missing fills
# ---------------------------------------------------------------------------

def test_backfill_recovers_more_than_one_page(journal_db, monkeypatch):
    monkeypatch.setattr(config.settings, 'JOURNAL_SYNC_USE', False)
    now = datetime.now(journal_sync.KST)
    for i in range(5):
        ts = (now - timedelta(minutes=30 - i)).strftime('%Y-%m-%d %H:%M:%S')
        _insert_fill(journal_db, odno=f'00000000{i}', custom_time=ts)
    assert _outbox(journal_db) == []

    monkeypatch.setattr(config.settings, 'JOURNAL_SYNC_USE', True)
    monkeypatch.setattr(journal_sync, '_BACKFILL_MAX_ROWS', 2)
    monkeypatch.setattr(journal_sync, '_fetch_last_sync', lambda: None)

    assert journal_sync.backfill_once() == (5, 5)
    assert journal_sync.pending_count() == 5


# ---------------------------------------------------------------------------
# 3. paper account opening is atomic
# ---------------------------------------------------------------------------

def test_paper_init_tables_rolls_back_partial_account_open(tmp_path, monkeypatch):
    path = tmp_path / 'paper_init8.db'
    original = db_manager.db.db_path
    monkeypatch.setattr(config, 'PAPER_DB_FILE_PATH', str(path), raising=False)
    monkeypatch.setattr(config, 'PAPER_SEED_CAPITAL', 5_000_000, raising=False)
    monkeypatch.setattr(config.session, 'is_paper', True, raising=False)
    db_manager.db.switch_path(str(path))
    try:
        db_manager.db.execute_query(
            "CREATE TABLE IF NOT EXISTS paper_state (key TEXT PRIMARY KEY, value TEXT)")
        db_manager.db.execute_query(
            "CREATE TRIGGER block_cash BEFORE INSERT ON paper_state "
            "WHEN NEW.key='cash' BEGIN SELECT RAISE(ABORT, 'boom'); END")
        with pytest.raises(Exception):
            paper_broker.init_tables()
        db_manager.db.execute_query("DROP TRIGGER block_cash")

        paper_broker.init_tables()
        assert paper_broker.get_seed() == 5_000_000
        assert paper_broker.get_cash() == 5_000_000
    finally:
        db_manager.db.close_all_connections()
        db_manager.db.switch_path(original)


# ---------------------------------------------------------------------------
# 4. fault-model fill + order state update are one transaction
# ---------------------------------------------------------------------------

def test_paper_fault_stage_rolls_back_ledger_on_order_update_failure(tmp_path, monkeypatch):
    path = tmp_path / 'paper_stage8.db'
    original = db_manager.db.db_path
    monkeypatch.setattr(config, 'PAPER_DB_FILE_PATH', str(path), raising=False)
    monkeypatch.setattr(config, 'PAPER_SEED_CAPITAL', 5_000_000, raising=False)
    monkeypatch.setattr(config.session, 'is_paper', True, raising=False)
    monkeypatch.setattr(paper_broker, '_current_price', lambda code, fallback=0.0: 70000.0)
    monkeypatch.setattr(paper_broker, '_market_open', lambda: True)
    monkeypatch.setattr(paper_broker, '_etf_untraded', lambda code, name: False)
    monkeypatch.setattr(config, 'PAPER_FAULT_MODEL', {
        "ENABLED": True, "SEED": 1, "REJECT_PROB": 0.0, "DELAY_PROB": 1.0,
        "DELAY_SECONDS": 30, "PARTIAL_PROB": 0.0, "PARTIAL_RATIO": 0.5,
        "REMAINDER_FILL_SECONDS": 0, "CANCEL_RACE_PROB": 0.0,
    }, raising=False)
    t = [datetime(2026, 10, 16, 10, 0, 0)]
    monkeypatch.setattr(paper_broker, '_now', lambda: t[0])
    db_manager.db.switch_path(str(path))
    try:
        paper_broker.init_tables()
        res = api.place_order("domestic", "buy", "005930", 10, 70000, "00")
        assert res['rt_cd'] == '0'
        odno = res['output']['ODNO']
        cash_before = paper_broker.get_cash()

        db_manager.db.execute_query(
            "CREATE TRIGGER block_order_update BEFORE UPDATE ON paper_orders "
            "BEGIN SELECT RAISE(ABORT, 'boom'); END")
        t[0] = t[0] + timedelta(seconds=31)
        with pytest.raises(Exception):
            paper_broker.get_fill_by_odno(odno)

        assert paper_broker.get_positions() == []
        assert paper_broker.get_fills() == []
        assert paper_broker.get_cash() == pytest.approx(cash_before)

        db_manager.db.execute_query("DROP TRIGGER block_order_update")
        fill = paper_broker.get_fill_by_odno(odno)
        assert fill and fill['qty'] == 10
        assert len(paper_broker.get_fills()) == 1
        assert paper_broker.get_positions()[0]['qty'] == 10
        assert paper_broker.get_order_state(odno)['status'] == 'filled'
    finally:
        db_manager.db.close_all_connections()
        db_manager.db.switch_path(original)
