"""Post-merge security audit regression tests for PRs #10, #11, #12.

Covers:
1. core/session.py:
   - Disk cache & recent-issue checks fail closed when KIS app key is cleared/empty.
   - TOSS token cache enforces app-key fingerprint isolation when TOSS_APP_KEY is set.
   - initialize(mode="3") clears stale KIS app_key/app_secret/hts_id.
   - Concurrent get_valid_token() / set_token() / _clear_memory_tokens() never return a
     stale token paired with a newly rotated app-key fingerprint.
2. config.py:
   - mask_sensitive() redacts opaque/base64 Bearer tokens containing + / =.
   - mask_sensitive() redacts hyphenated CANO= and query-string accountNo=.
3. modules/journal_sync.py:
   - _mark_result() masks sensitive error bodies before storing journal_outbox.last_error.
"""
import json
import threading
from datetime import datetime, timedelta

import config
from core.session import SessionManager
from modules import journal_sync


def _expiry(hours=12):
    return (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def test_session_disk_cache_fails_closed_when_kis_app_key_cleared(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    s = SessionManager()
    s.real_app_key = "REAL-KEY"
    s.set_token("REAL", "tok-real", _expiry())

    # Simulate switching to a mode with empty real_app_key (e.g. PAPER_MARKET_DATA=toss)
    s._clear_memory_tokens()
    s.real_app_key = ""
    assert s.get_valid_token("REAL") is None
    assert s.get_valid_token("REAL", force_disk_reload=True) is None
    assert s.is_token_recently_issued("REAL", seconds=60) is False


def test_session_auto_disk_cache_fails_closed_when_app_key_cleared(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    s = SessionManager()
    s.auto_app_key = "AUTO-KEY"
    s.set_token("AUTO", "tok-auto", _expiry())

    s._clear_memory_tokens()
    s.auto_app_key = ""
    assert s.get_valid_token("AUTO", force_disk_reload=True) is None
    assert s.is_token_recently_issued("AUTO", seconds=60) is False


def test_session_toss_token_honors_app_key_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    s = SessionManager()
    s.toss_app_key = "TOSS-KEY-1"
    s.set_token("TOSS", "tok-toss-1", _expiry())

    with open(config.TOKEN_CACHE_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    assert raw["TOSS"]["app_key_fp"]
    assert "TOSS-KEY-1" not in json.dumps(raw)

    assert s.get_valid_token("TOSS", force_disk_reload=True) == "tok-toss-1"
    assert s.is_token_recently_issued("TOSS", seconds=60) is True

    # Rotating or clearing TOSS_APP_KEY invalidates the cached token.
    s.toss_app_key = "TOSS-KEY-2"
    assert s.get_valid_token("TOSS", force_disk_reload=True) is None
    assert s.is_token_recently_issued("TOSS", seconds=60) is False

    s.toss_app_key = ""
    assert s.get_valid_token("TOSS", force_disk_reload=True) is None
    assert s.is_token_recently_issued("TOSS", seconds=60) is False


def test_initialize_mode_3_clears_stale_kis_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    monkeypatch.setattr(config.console, "print", lambda *a, **k: None)
    monkeypatch.setenv("REAL_APP_KEY", "REAL-KEY")
    monkeypatch.setenv("REAL_APP_SECRET", "REAL-SECRET")
    monkeypatch.setenv("REAL_HTS_ID", "hts-user")
    monkeypatch.setenv("TOSS_APP_KEY", "TOSS-KEY")
    monkeypatch.setenv("TOSS_APP_SECRET", "TOSS-SECRET")

    s = SessionManager()
    s.app_key = "REAL-KEY"
    s.app_secret = "REAL-SECRET"
    s.hts_id = "hts-user"
    s.set_token("REAL", "tok-real", _expiry())

    s.initialize(mode="3")
    assert s.app_key == ""
    assert s.app_secret == ""
    assert s.hts_id == ""
    assert s.real_access_token == ""
    assert s.real_token_app_key_fp is None


def test_session_get_valid_token_serialized_against_concurrent_rotation(tmp_path, monkeypatch):
    """get_valid_token() must hold _TOKEN_CACHE_LOCK across memory/disk checks and write-back."""
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    s = SessionManager()
    s.real_app_key = "KEY-OLD"
    s.set_token("REAL", "tok-old", _expiry())
    s._clear_memory_tokens()

    in_disk_read = threading.Event()
    allow_finish = threading.Event()
    writer_entered = threading.Event()
    writer_done = threading.Event()
    orig_load = s._load_token_cache

    def slow_load():
        data = orig_load()
        in_disk_read.set()
        allow_finish.wait(timeout=5)
        return data

    monkeypatch.setattr(s, "_load_token_cache", slow_load)

    reader_result = []

    def reader():
        reader_result.append(s.get_valid_token("REAL", force_disk_reload=True))

    def writer():
        assert in_disk_read.wait(timeout=5)
        writer_entered.set()
        s.real_app_key = "KEY-NEW"
        s.set_token("REAL", "tok-new", _expiry())
        writer_done.set()

    t_reader = threading.Thread(target=reader)
    t_writer = threading.Thread(target=writer)
    t_reader.start()
    t_writer.start()

    assert writer_entered.wait(timeout=5)
    # While reader holds _TOKEN_CACHE_LOCK inside disk reload, set_token must wait
    # so it cannot interleave a new app_key_fp onto the stale disk token write-back.
    assert not writer_done.wait(timeout=0.15)
    allow_finish.set()

    t_reader.join(timeout=5)
    t_writer.join(timeout=5)
    assert writer_done.is_set()
    # After both finish, the memory token matches the current KEY-NEW token.
    assert s.get_valid_token("REAL") == "tok-new"
    assert s.real_token_app_key_fp == s._app_key_fingerprint("KEY-NEW")


def test_mask_sensitive_opaque_bearer_and_query_accounts():
    out_bearer = config.mask_sensitive("Authorization: Bearer abc+def/ghi=123")
    assert "abc+def" not in out_bearer
    assert "+def/ghi=123" not in out_bearer
    assert "Bearer ***MASKED***" in out_bearer

    out_cano_hy = config.mask_sensitive("CANO=12-34-5678&foo=1")
    assert "12-34" not in out_cano_hy
    assert "5678" in out_cano_hy

    out_acc_qs = config.mask_sensitive("accountNo=1234567890&foo=1")
    assert "123456" not in out_acc_qs
    assert "7890" in out_acc_qs

    out_acc_short = config.mask_sensitive("accountNo=123&foo=1")
    assert "123" not in out_acc_short
    assert "accountNo=****" in out_acc_short


def test_journal_mark_result_masks_last_error_before_db_write(monkeypatch):
    captured = []

    class DummyCursor:
        rowcount = 0

        def execute(self, sql, params=()):
            captured.append((sql, params))

    class DummyConn:
        def cursor(self):
            return DummyCursor()

        def commit(self):
            pass

    monkeypatch.setattr(journal_sync, "_run_db", lambda fn: fn(DummyConn()))
    raw_err = '401: {"access_token":"SECRET_TOK_999","accountNo":"1234567890"}'
    journal_sync._mark_result({1: (False, None, raw_err, False)}, "2026-12-23 00:00:00")

    update_params = [params for sql, params in captured if "last_error = ?" in sql]
    assert update_params
    stored_error = update_params[0][2]
    assert "SECRET_TOK_999" not in stored_error
    assert "123456" not in stored_error
    assert "***MASKED***" in stored_error
    assert "7890" in stored_error
