"""Round 9 regression tests — memory token cache must honor app-key isolation.

The file cache (token_cache.json) already checks the issuing app key fingerprint,
but the memory fast-path only checked expiry. After rotating an app key (or
switching mode/paper→real in the same process), get_valid_token() could return a
still-unexpired memory token issued for the old app key, and initialize() left
memory tokens from a previous mode in place.
"""
from datetime import datetime, timedelta

import config


def _expiry(hours=12):
    return (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def test_memory_token_rejected_after_app_key_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    from core.session import SessionManager

    s = SessionManager()
    s.real_app_key = "VIRT-KEY"
    s.auto_app_key = "AUTO-KEY"
    s.set_token("REAL", "tok-paper", _expiry())
    assert s.real_access_token == "tok-paper"

    # File cache is still the old key; memory path must not bypass the fingerprint check.
    s.real_app_key = "REAL-KEY"
    assert s.get_valid_token("REAL") is None
    assert s.real_access_token == ""

    # Control: same app key still uses the memory fast-path.
    s2 = SessionManager()
    s2.real_app_key = "REAL-KEY"
    s2.set_token("REAL", "tok-real", _expiry())
    assert s2.get_valid_token("REAL") == "tok-real"


def test_auto_memory_token_rejected_after_app_key_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    from core.session import SessionManager

    s = SessionManager()
    s.auto_app_key = "AUTO-OLD"
    s.set_token("AUTO", "tok-auto-old", _expiry())
    s.auto_app_key = "AUTO-NEW"
    assert s.get_valid_token("AUTO") is None
    assert s.auto_access_token == ""


def test_initialize_clears_memory_tokens_for_new_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOKEN_CACHE_FILE", str(tmp_path / "token_cache.json"))
    monkeypatch.setattr(config.console, "print", lambda *a, **k: None)
    from core.session import SessionManager

    s = SessionManager()
    s.real_app_key = "REAL-KEY"
    s.auto_app_key = "AUTO-KEY"
    s.set_token("REAL", "tok-real", _expiry())
    s.set_token("AUTO", "tok-auto", _expiry())
    assert s.real_access_token and s.auto_access_token

    s.initialize(mode="2")
    assert s.real_access_token == "" and s.auto_access_token == ""
    assert s.real_token_expired == "" and s.auto_token_expired == ""
    assert s.real_token_app_key_fp is None and s.auto_token_app_key_fp is None
