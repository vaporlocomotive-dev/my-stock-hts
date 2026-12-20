"""Unit tests for isolated paper pilots: tools/us_paper_pilot.py and tools/kr_intraday_pilot.py."""
from datetime import datetime, timedelta, timezone
import sqlite3
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from brokers import toss_api
from tools import kr_intraday_pilot as kr
from tools import us_paper_pilot as us

KST = ZoneInfo("Asia/Seoul")


def _qqq_history(closes):
    base = datetime(2025, 10, 1)
    out = []
    cur = 0
    i = 0
    while cur < len(closes):
        dt = base + timedelta(days=i)
        i += 1
        if dt.weekday() >= 5:
            continue
        px = float(closes[cur])
        out.append((dt.date().isoformat(), px, px))
        cur += 1
    return out


def test_us_regime_hysteresis_transitions():
    # 250 flat sessions at 100 -> SMA200 = 100 (bull)
    bars_bull = _qqq_history([100.0] * 250)
    next_day = "2026-12-01"
    prior = bars_bull[-1][0]
    reg, last_c, sma = us.compute_regime(bars_bull, next_day, prior)
    assert reg == "bull" and last_c == 100.0 and sma == 100.0

    # Drop to 96 (< 100 * 0.97) -> flips bull -> bear; then bounce to 98 (-2%, < 1.03*sma) -> stays bear
    bars_drop = _qqq_history([100.0] * 250 + [96.0, 98.0])
    reg_drop, last_c2, sma2 = us.compute_regime(bars_drop, "2026-12-01", bars_drop[-1][0])
    assert reg_drop == "bear" and last_c2 == 98.0 and sma2 < 100.0

    # Rally to 105 (> sma * 1.03) -> flips bear -> bull
    bars_recover = _qqq_history([100.0] * 250 + [96.0, 98.0, 105.0])
    reg_up, last_c3, _ = us.compute_regime(bars_recover, "2026-12-01", bars_recover[-1][0])
    assert reg_up == "bull" and last_c3 == 105.0

    # Missing prior session raises ValueError
    with pytest.raises(ValueError, match="missing prior session"):
        us.compute_regime(bars_bull, next_day, "1999-01-01")


def test_us_rebalance_step_initial_dca_band_and_regime_flip():
    # 1. Initial allocation ($3,000 + $7) in bear regime -> 20% TQQQ / 80% SGOV, 0 sells
    s0 = us.rebalance_step(
        0.0, 0.0, 0.0, None, 0.0,
        regime="bear", tqqq_px=50.0, sgov_px=100.0,
        seed_usd=3000.0, daily_usd=7.0,
    )
    assert s0["reason"] == "initial_alloc"
    assert s0["sells_count"] == 0 and s0["cash_usd"] == 0.0
    assert s0["contributed_usd"] == 3007.0
    t_val0 = s0["tqqq_shares"] * 50.0
    s_val0 = s0["sgov_shares"] * 100.0
    assert 0.19 < t_val0 / (t_val0 + s_val0) < 0.21

    # 2. Normal day within band (same bear regime, weight ~20%) -> daily $7 routed without selling
    s1 = us.rebalance_step(
        s0["cash_usd"], s0["tqqq_shares"], s0["sgov_shares"], "bear", s0["contributed_usd"],
        regime="bear", tqqq_px=50.0, sgov_px=100.0,
        seed_usd=3000.0, daily_usd=7.0,
    )
    assert s1["reason"] in ("daily_dca_tqqq", "daily_dca_sgov")
    assert s1["sells_count"] == 0
    assert s1["contributed_usd"] == 3014.0

    # 3. TQQQ surges -> pre_weight >= 30% (>= +10%p over 20% bear target) -> band_rebal_down sells TQQQ
    s2 = us.rebalance_step(
        s1["cash_usd"], s1["tqqq_shares"], s1["sgov_shares"], "bear", s1["contributed_usd"],
        regime="bear", tqqq_px=100.0, sgov_px=100.0,
        seed_usd=3000.0, daily_usd=7.0,
    )
    assert s2["reason"] == "band_rebal_down"
    assert s2["sells_count"] == 1 and s2["tqqq_delta"] < 0 and s2["sgov_delta"] > 0

    # 4. Regime flips bear -> bull (20% -> 60% target) -> sells SGOV, buys TQQQ
    s3 = us.rebalance_step(
        s2["cash_usd"], s2["tqqq_shares"], s2["sgov_shares"], "bear", s2["contributed_usd"],
        regime="bull", tqqq_px=100.0, sgov_px=100.0,
        seed_usd=3000.0, daily_usd=7.0,
    )
    assert s3["reason"] == "regime_flip_bull"
    assert s3["sells_count"] == 1 and s3["tqqq_delta"] > 0 and s3["sgov_delta"] < 0
    eq3 = s3["tqqq_shares"] * 100.0 + s3["sgov_shares"] * 100.0
    assert 0.58 < (s3["tqqq_shares"] * 100.0) / eq3 < 0.62


def test_us_observe_clock_skew_fractional_cutoff_and_idempotency():
    qqq_bars = _qqq_history([100.0] * 255 + [95.0])  # bear
    prior = qqq_bars[-1][0]
    day = "2026-12-01"
    opening = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)
    closing = datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 1, 14, 35, 0, tzinfo=timezone.utc)

    def mk_quotes(qt_dt, tqqq_p="50.00", sgov_p="100.00"):
        ts = qt_dt.isoformat()
        return {
            "TQQQ": {"symbol": "TQQQ", "currency": "USD", "lastPrice": tqqq_p, "timestamp": ts},
            "SGOV": {"symbol": "SGOV", "currency": "USD", "lastPrice": sgov_p, "timestamp": ts},
            "QQQ": {"symbol": "QQQ", "currency": "USD", "lastPrice": "650.00", "timestamp": ts},
        }

    with sqlite3.connect(":memory:") as db:
        us.schema(db)

        # 1. Stale quote (>180s) is rejected
        assert us.observe(db, mk_quotes(now - timedelta(seconds=200)), now, day, prior, opening, closing, qqq_bars) is False
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0

        # 2. Normal hours with -4s negative clock skew accepted -> allocates seed+daily once
        assert us.observe(db, mk_quotes(now + timedelta(seconds=4)), now, day, prior, opening, closing, qqq_bars) is True
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
        row = db.execute("SELECT regime, reason, contributed_usd FROM decisions WHERE session=?", (day,)).fetchone()
        assert row == ("bear", "initial_alloc", 3007.0)

        # 3. Duplicate poll in same session does NOT re-add $7; only updates marks
        later = now + timedelta(minutes=10)
        assert us.observe(db, mk_quotes(later, tqqq_p="55.00"), later, day, prior, opening, closing, qqq_bars) is True
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
        assert db.execute("SELECT contributed_usd, tqqq_px FROM marks WHERE session=?", (day,)).fetchone() == (3007.0, 55.0)

        # 4. Final-hour window (closing - 30m) on next session marks equity WITHOUT placing fractional decision
        day2 = "2026-12-02"
        open2 = opening + timedelta(days=1)
        close2 = closing + timedelta(days=1)
        final_hour2 = close2 - timedelta(minutes=30)
        assert us.observe(db, mk_quotes(final_hour2, tqqq_p="56.00"), final_hour2, day2, prior, open2, close2, qqq_bars) is True
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 2
        assert db.execute("SELECT tqqq_px FROM marks WHERE session=?", (day2,)).fetchone()[0] == 56.0


def _synthetic_toss_1m(days=8, start_price=50000.0, step_per_bar=20.0):
    """Build synthetic Toss end-of-minute 1m candles (09:01..15:30 KST)."""
    raw = []
    px = start_price
    d0 = datetime(2026, 11, 20, 9, 0, tzinfo=KST)
    cur_days = 0
    offset = 0
    while cur_days < days:
        day_dt = d0 + timedelta(days=offset)
        offset += 1
        if day_dt.weekday() >= 5:
            continue
        cur_days += 1
        for m in range(1, 391):  # 09:01 .. 15:30
            ts = day_dt + timedelta(minutes=m)
            o = px
            c = px + step_per_bar / 30.0
            raw.append({
                "timestamp": ts.isoformat(),
                "openPrice": f"{o:.0f}", "highPrice": f"{max(o, c) + 5:.0f}",
                "lowPrice": f"{min(o, c) - 5:.0f}", "closePrice": f"{c:.0f}",
                "volume": "1000", "currency": "KRW",
            })
            px = c
    return raw


def test_kr_resample_shifts_end_of_minute_and_excludes_in_progress_bar():
    raw = _synthetic_toss_1m(days=7)
    last_day = datetime.fromisoformat(raw[-1]["timestamp"]).astimezone(KST).date()
    # At 10:15 KST, the 09:30..10:00 bar is complete, while 10:00..10:30 is still in progress and must be excluded.
    now_utc = datetime(last_day.year, last_day.month, last_day.day, 10, 15, tzinfo=KST).astimezone(timezone.utc)
    bars = kr.build_completed_bars(raw, "30m", now_utc)
    assert not bars.empty
    assert bars.index[-1] == pd.Timestamp(last_day.year, last_day.month, last_day.day, 9, 30, tzinfo=KST)
    # No >= 15:00 bars (closing auction excluded)
    assert (bars["hhmm"] < 1500).all()
    assert (bars["hhmm"] >= 900).all()


def test_kr_pilot_causal_buy_stop_and_idempotency():
    raw = _synthetic_toss_1m(days=8, start_price=50000.0, step_per_bar=50.0)
    last_day = datetime.fromisoformat(raw[-1]["timestamp"]).astimezone(KST).date()
    now_buy = datetime(last_day.year, last_day.month, last_day.day, 10, 1, tzinfo=KST).astimezone(timezone.utc)
    bars = kr.build_completed_bars(raw, "30m", now_buy)
    opening = datetime(last_day.year, last_day.month, last_day.day, 9, 0, tzinfo=KST).astimezone(timezone.utc)
    cont_end = datetime(last_day.year, last_day.month, last_day.day, 15, 20, tzinfo=KST).astimezone(timezone.utc)

    with sqlite3.connect(":memory:") as db:
        kr.init_schema(db)
        # Slightly ahead quote timestamp (-2s skew) should be accepted and trigger breakout buy
        q = {
            "symbol": "122630", "currency": "KRW", "lastPrice": str(bars.iloc[-1]["close"]),
            "timestamp": (now_buy + timedelta(seconds=2)).isoformat(),
        }
        ok, meta = kr.observe(db, "122630", "30m", q, now_buy, opening, cont_end, bars, slippage=0.0005)
        assert ok and meta is not None
        cash, shares, entry_krw, peak_krw = kr.load_account(db)
        assert shares > 0 and entry_krw % 5 == 0 and cash >= 0
        # Verify ETF fee (0.0177%) and cash accounting match exactly
        row = db.execute("SELECT delta, fill_krw, fee_krw, cash_krw FROM decisions").fetchone()
        assert row[0] == shares and row[2] == int(shares * row[1] * kr.ETF_FEE_RATE)
        assert row[3] == kr.SEED_KRW - shares * row[1] - row[2]

        # Re-observing same completed bar must NOT duplicate the order
        ok2, meta2 = kr.observe(db, "122630", "30m", q, now_buy + timedelta(seconds=20), opening, cont_end, bars, slippage=0.0005)
        assert ok2 and meta2 is None
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1

        # Next bar drops -5% -> triggers hard stop exit at ETF 5-KRW tick
        bars_drop = bars.copy()
        next_idx = bars_drop.index[-1] + pd.Timedelta(minutes=30)
        crash_px = entry_krw * 0.94
        bars_drop.loc[next_idx] = {
            "open": crash_px, "high": crash_px, "low": crash_px, "close": crash_px,
            "volume": 5000.0, "day": last_day.isoformat(), "hhmm": 1000,
            "bar_end": (next_idx + pd.Timedelta(minutes=30)).isoformat(),
            "open_min": 540, "cont_end_min": 900,
        }
        now_sell = datetime(last_day.year, last_day.month, last_day.day, 10, 31, tzinfo=KST).astimezone(timezone.utc)
        q_sell = {"symbol": "122630", "currency": "KRW", "lastPrice": f"{crash_px:.0f}", "timestamp": now_sell.isoformat()}
        ok3, meta3 = kr.observe(db, "122630", "30m", q_sell, now_sell, opening, cont_end, bars_drop, slippage=0.0005)
        assert ok3 and meta3 is not None
        cash2, shares2, _, _ = kr.load_account(db)
        assert shares2 == 0 and cash2 < kr.SEED_KRW
        last_dec = db.execute("SELECT action, reason, delta, fill_krw, fee_krw FROM decisions ORDER BY bar_ts DESC LIMIT 1").fetchone()
        assert last_dec[0] == "sell" and last_dec[1] == "hard_stop" and last_dec[2] == -shares
        assert last_dec[3] % 5 == 0 and last_dec[4] == int(shares * last_dec[3] * kr.ETF_FEE_RATE)


def test_kr_pilot_blocks_private_toss_endpoints(monkeypatch):
    monkeypatch.setenv("TOSS_APP_KEY", "TEST_KEY")
    monkeypatch.setenv("TOSS_APP_SECRET", "TEST_SECRET")
    kr.initialize_quotes()
    with patch.object(toss_api, "get_access_token") as tok, \
         pytest.raises(toss_api.TossApiError, match="paper-read-only"):
        toss_api.create_order("122630", "BUY", quantity=1, price=58000)
    tok.assert_not_called()


def test_pilot_ctl_status_stop_stale_pid_and_ensure(tmp_path, monkeypatch):
    import json
    from tools import pilot_ctl

    us_dir = tmp_path / pilot_ctl.PILOTS["us"]["folder"]
    kr_dir = tmp_path / pilot_ctl.PILOTS["kr"]["folder"]
    us_dir.mkdir(parents=True)
    kr_dir.mkdir(parents=True)

    # Seed valid SQLite + status.json where US has a recycled/unrelated PID and KR has a STOP file
    with sqlite3.connect(us_dir / pilot_ctl.PILOTS["us"]["db"]) as db:
        us.schema(db)
    (us_dir / "status.json").write_text(json.dumps({
        "pid": 999991, "state": "waiting", "through_us_date": "2026-12-31",
        "marked_equity_usd": 3000.0, "decisions": 3, "fills": 3, "error": None,
    }), encoding="utf-8")
    (us_dir / "STOP").write_text("stop\n", encoding="ascii")

    # Dead / unrelated cmdline must be treated as NOT alive
    monkeypatch.setattr(pilot_ctl, "_pid_cmdline", lambda pid: "C:/Windows/System32/svchost.exe" if pid == 999991 else "python tools/kr_intraday_pilot.py")
    st_us = pilot_ctl.read_pilot_status("us", base_dir=tmp_path)
    assert st_us["alive"] is False and st_us["sqlite_integrity"] == "ok" and st_us["stop_file"] is True

    # Already running KR pilot is skipped, dead US pilot clears STOP and spawns with exact CLI args
    (kr_dir / "status.json").write_text(json.dumps({"pid": 12345, "state": "regular"}), encoding="utf-8")
    spawned = []

    def fake_spawn(cmd, folder, base_dir):
        spawned.append(cmd)
        return 54321

    res = pilot_ctl.ensure_pilots(["us", "kr"], through="2026-12-31", python_exe="py.exe", base_dir=tmp_path, spawn_fn=fake_spawn)
    assert res[0] == {"name": "us", "action": "started", "pid": 54321, "through": "2026-12-31"}
    assert res[1] == {"name": "kr", "action": "already_running", "pid": 12345}
    assert not (us_dir / "STOP").exists()
    assert spawned == [[
        "py.exe", str(tmp_path / "tools/us_paper_pilot.py"), "forward",
        "--folder", str(us_dir), "--through", "2026-12-31",
    ]]

    # stop_pilots creates ASCII STOP without removing database
    stop_res = pilot_ctl.stop_pilots(["us", "kr"], base_dir=tmp_path)
    assert len(stop_res) == 2
    assert (us_dir / "STOP").read_text(encoding="ascii").strip() == "stop"
    assert (us_dir / pilot_ctl.PILOTS["us"]["db"]).exists()
