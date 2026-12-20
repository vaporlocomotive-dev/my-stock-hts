"""Regression tests for pilot & ops tooling hardening (2026-12-19).

Covers:
- tools/us_paper_pilot.py
- tools/kr_intraday_pilot.py
- tools/pilot_ctl.py
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import api
from tools import kr_intraday_pilot as kr
from tools import pilot_ctl
from tools import us_paper_pilot as us

KST = ZoneInfo("Asia/Seoul")


def _qqq_history(closes: list[float], start: datetime = datetime(2025, 1, 2)) -> list[tuple[str, float, float]]:
    """Generate synthetic weekday (day, open, close) tuples for QQQ."""
    out = []
    idx = 0
    day_offset = 0
    while idx < len(closes):
        dt = start + timedelta(days=day_offset)
        day_offset += 1
        if dt.weekday() >= 5:
            continue
        px = float(closes[idx])
        out.append((dt.date().isoformat(), px, px))
        idx += 1
    return out


def _make_1m_candles_kst(
    day: str,
    start_hhmm: tuple[int, int],
    end_hhmm: tuple[int, int],
    base_price: float = 20000.0,
) -> list[dict]:
    """Create Toss-style 1m candles (timestamps mark end-of-minute in KST)."""
    y, m, d = map(int, day.split("-"))
    cur = datetime(y, m, d, start_hhmm[0], start_hhmm[1], tzinfo=KST)
    end = datetime(y, m, d, end_hhmm[0], end_hhmm[1], tzinfo=KST)
    candles = []
    i = 0
    while cur < end:
        # Toss timestamp is end-of-minute (+1m from bar start)
        end_ts = cur + timedelta(minutes=1)
        px = base_price + (i % 5) * 10
        candles.append({
            "timestamp": end_ts.isoformat(),
            "openPrice": px,
            "highPrice": px + 20,
            "lowPrice": px - 10,
            "closePrice": px + 5,
            "volume": 100,
            "currency": "KRW",
        })
        cur += timedelta(minutes=1)
        i += 1
    return candles


def _make_breakout_bars(
    last_bar_kst: datetime,
    step_min: int = 15,
    open_min: int = 600,
    cont_end_min: int = 960,
    n_warmup: int = 70,
) -> pd.DataFrame:
    """Build >=65 completed bars ending at `last_bar_kst` with EMA20>EMA60 and final close > HH20."""
    timestamps = []
    cur = last_bar_kst - timedelta(days=2)
    cur = cur.replace(hour=open_min // 60, minute=open_min % 60, second=0, microsecond=0)
    # Generate warmup bars across prior sessions cleanly below last_bar_kst
    while len(timestamps) < n_warmup:
        bar_min = cur.hour * 60 + cur.minute
        if open_min <= bar_min < cont_end_min and cur < last_bar_kst:
            timestamps.append(cur)
        cur += timedelta(minutes=step_min)
        if cur.hour * 60 + cur.minute >= cont_end_min:
            cur = (cur + timedelta(days=1)).replace(
                hour=open_min // 60, minute=open_min % 60, second=0, microsecond=0
            )
        if cur >= last_bar_kst:
            break
    # Ensure exact count before last_bar_kst by stepping backward if needed
    if len(timestamps) < 65:
        timestamps = [last_bar_kst - timedelta(minutes=step_min * (66 - i)) for i in range(66)]
    timestamps.append(last_bar_kst)

    rows = []
    for idx, ts in enumerate(timestamps):
        if idx < len(timestamps) - 1:
            base = 18000.0 + idx * 30.0
            o, h, l, c = base, base + 40.0, base - 30.0, base + 10.0
        else:
            # Strong breakout above rolling HH20 while EMA20 > EMA60
            prev_top = 18000.0 + (len(timestamps) - 2) * 30.0 + 40.0
            o, h, l, c = prev_top + 100.0, prev_top + 400.0, prev_top + 50.0, prev_top + 350.0
        rows.append({
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": 1000.0,
            "day": ts.strftime("%Y-%m-%d"),
            "hhmm": ts.hour * 100 + ts.minute,
            "bar_end": (ts + timedelta(minutes=step_min)).isoformat(),
            "open_min": open_min,
            "cont_end_min": cont_end_min,
        })
    return pd.DataFrame(rows, index=pd.DatetimeIndex(timestamps))


# ---------------------------------------------------------------------------
# 1. us_paper_pilot.rebalance_step() when bull_weight == bear_weight
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prev_regime,regime,bull_w,bear_w,band", [
    ("bull", "bear", 0.60, 0.60, 0.10),
    ("bear", "bull", 0.60, 0.60, 0.10),
    ("bull", "bear", 1.00, 1.00, 9.99),
])
def test_us_rebalance_step_no_regime_flip_or_sells_when_weights_equal(
    prev_regime, regime, bull_w, bear_w, band
):
    # Portfolio already aligned near target weight (60/40 or 100/0)
    tqqq_px, sgov_px = 50.0, 100.0
    total = 3000.0
    tqqq_sh = (total * bull_w) / tqqq_px
    sgov_sh = (total * (1.0 - bull_w)) / sgov_px

    res = us.rebalance_step(
        cash_usd=0.0,
        tqqq_sh=tqqq_sh,
        sgov_sh=sgov_sh,
        prev_regime=prev_regime,
        contributed_usd=total,
        regime=regime,
        tqqq_px=tqqq_px,
        sgov_px=sgov_px,
        seed_usd=3000.0,
        daily_usd=7.0,
        bull_weight=bull_w,
        bear_weight=bear_w,
        band=band,
    )

    assert not res["reason"].startswith("regime_flip_")
    assert res["reason"] in ("daily_dca_tqqq", "daily_dca_sgov")
    assert res["sells_count"] == 0
    assert res["tqqq_delta"] >= 0
    assert res["sgov_delta"] >= 0


# ---------------------------------------------------------------------------
# 2. us_paper_pilot.compute_regime(..., prev_regime='bear') incremental update
# ---------------------------------------------------------------------------

def test_us_compute_regime_incremental_from_prev_regime_survives_dropped_bars():
    # Full 401 bars: drop to 92 at index 200 triggers bear, then 199 bars at 100 + final bar at 101.
    # Dropping the oldest 201 bars leaves 200 bars all in [100, 101] where full replay would forget the bear state.
    full_closes = [100.0] * 200 + [92.0] + [100.0] * 199 + [101.0]
    full_bars = _qqq_history(full_closes)
    trimmed_bars = full_bars[-200:]  # oldest 201 bars dropped -> only 200 bars remain (all in [100, 101])
    prior = trimmed_bars[-1][0]
    day = "2027-01-05"

    # Without prev_regime, 200 bars fails the 250-bar cold-start requirement.
    with pytest.raises(ValueError, match="Incomplete QQQ history"):
        us.compute_regime(trimmed_bars, day, prior)

    # With prev_regime='bear', incremental 200-SMA stays 'bear' since 101.0 <= sma200 * 1.03 (~103.005).
    reg, close_val, sma200 = us.compute_regime(trimmed_bars, day, prior, prev_regime="bear")
    assert reg == "bear"
    assert close_val == 101.0
    assert sma200 == pytest.approx(100.005, abs=1e-4)

    # Even with 250 flat/101 bars (where cold start would return 'bull'), prev_regime='bear' stays 'bear'.
    flat_250 = _qqq_history([100.0] * 249 + [101.0])
    cold_reg, _, _ = us.compute_regime(flat_250, day, flat_250[-1][0])
    inc_reg, _, _ = us.compute_regime(flat_250, day, flat_250[-1][0], prev_regime="bear")
    assert cold_reg == "bull"
    assert inc_reg == "bear"

    # Crossing above +3% band flips incremental 'bear' -> 'bull'.
    breakout_bars = _qqq_history([100.0] * 199 + [104.0])
    reg_flip, _, _ = us.compute_regime(breakout_bars, day, breakout_bars[-1][0], prev_regime="bear")
    assert reg_flip == "bull"


def test_us_compute_regime_prev_session_replays_missed_session_gap():
    # Decisions row for D1 only evaluated bars strictly before D1.
    # If D2 was missed and D1 dropped below -3% (96.0) then D2 rebounded to 100.0,
    # resuming on D3 with prev_session=D1 must evaluate D1 first and flip bull -> bear.
    bars = _qqq_history([100.0] * 200 + [96.0, 100.0])
    d1, d2 = bars[-2][0], bars[-1][0]
    d3 = "2027-01-05"

    reg, close_val, _ = us.compute_regime(
        bars, d3, d2, prev_regime="bull", prev_session=d1
    )
    assert reg == "bear"
    assert close_val == 100.0

    # Same-day restart (prev_session == d3) stays idempotent using the last completed bar.
    reg_same, _, _ = us.compute_regime(
        bars, d3, d2, prev_regime="bear", prev_session=d3
    )
    assert reg_same == "bear"


# ---------------------------------------------------------------------------
# 3. us_paper_pilot.save_json() atomic write & temp cleanup on PermissionError
# ---------------------------------------------------------------------------

def test_us_save_json_atomic_and_cleans_temp_on_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    us.save_json(target, {"state": "ok", "n": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"state": "ok", "n": 1}
    assert list(tmp_path.glob("*.tmp")) == []

    # Permanent PermissionError (with winerror=32 retry path exercised without sleeping)
    sleep_calls = []
    monkeypatch.setattr(us.time, "sleep", lambda s: sleep_calls.append(s))

    def fail_replace(self, dst):
        exc = PermissionError("Access denied / sharing violation")
        exc.winerror = 32
        raise exc

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(PermissionError):
        us.save_json(target, {"state": "corrupt", "n": 2})

    # Retried 4 sleeps (5 attempts), temp file cleaned up, original file intact
    assert len(sleep_calls) == 4
    assert list(tmp_path.glob("*.tmp")) == []
    assert json.loads(target.read_text(encoding="utf-8")) == {"state": "ok", "n": 1}


# ---------------------------------------------------------------------------
# 4. kr_intraday_pilot.build_completed_bars() shifted CSAT hours (60, 60)
# ---------------------------------------------------------------------------

def test_kr_build_completed_bars_respects_csat_shift_and_sets_latest_1m_ts(monkeypatch):
    monkeypatch.setattr(api, "krx_session_shift", lambda yyyymmdd: (60, 60))

    day = "2026-11-19"
    # Include pre-open 09:00..10:00 (must be excluded), continuous 10:00..16:00 (must be included),
    # and post-continuous 16:00..16:15 (must be excluded for 30m).
    raw = _make_1m_candles_kst(day, (9, 0), (16, 15))
    now_utc = datetime(2026, 11, 19, 16, 20, tzinfo=KST).astimezone(timezone.utc)

    bars = kr.build_completed_bars(raw, "30m", now_utc)
    assert not bars.empty
    # Shifted 30m bars: 10:00, 10:30, ..., 15:30 (12 bars total)
    assert bars.index[0] == pd.Timestamp("2026-11-19 10:00:00+09:00")
    assert bars.index[-1] == pd.Timestamp("2026-11-19 15:30:00+09:00")
    assert len(bars) == 12
    assert (bars["open_min"] == 600).all()
    assert (bars["cont_end_min"] == 960).all()
    assert bars.attrs["latest_1m_ts"] == pd.Timestamp("2026-11-19 15:59:00+09:00")

    # Even when no 30m bar has completed yet (10:15 KST), latest_1m_ts is still recorded.
    early_raw = _make_1m_candles_kst(day, (9, 0), (10, 15))
    early_now_utc = datetime(2026, 11, 19, 10, 15, tzinfo=KST).astimezone(timezone.utc)
    early_bars = kr.build_completed_bars(early_raw, "30m", early_now_utc)
    assert early_bars.empty
    assert early_bars.attrs["latest_1m_ts"] == pd.Timestamp("2026-11-19 10:14:00+09:00")


# ---------------------------------------------------------------------------
# 5. kr_intraday_pilot.evaluate_bar() shifted CSAT open_min / cont_end_min
# ---------------------------------------------------------------------------

def test_kr_evaluate_bar_respects_shifted_csat_open_and_close_bounds():
    # CSAT day: open_min = 600 (10:00), cont_end_min = 960 (16:00)
    # 10:00 opening bar must NOT buy (requires bar_min >= open_min + 15 = 10:15)
    bars_1000 = _make_breakout_bars(
        datetime(2026, 11, 19, 10, 0, tzinfo=KST), step_min=15, open_min=600, cont_end_min=960
    )
    act_1000, reason_1000, _ = kr.evaluate_bar(bars_1000, shares=0, entry_krw=0, peak_krw=0.0)
    assert (act_1000, reason_1000) == ("hold", "wait")

    # 10:15 bar IS eligible and triggers buy
    bars_1015 = _make_breakout_bars(
        datetime(2026, 11, 19, 10, 15, tzinfo=KST), step_min=15, open_min=600, cont_end_min=960
    )
    act_1015, reason_1015, _ = kr.evaluate_bar(bars_1015, shares=0, entry_krw=0, peak_krw=0.0)
    assert (act_1015, reason_1015) == ("buy", "donch20_up")

    # 15:30 bar IS eligible on CSAT day (normal day cont_end_min=900 would reject it)
    bars_1530 = _make_breakout_bars(
        datetime(2026, 11, 19, 15, 30, tzinfo=KST), step_min=30, open_min=600, cont_end_min=960
    )
    act_1530, reason_1530, _ = kr.evaluate_bar(bars_1530, shares=0, entry_krw=0, peak_krw=0.0)
    assert (act_1530, reason_1530) == ("buy", "donch20_up")

    # 16:00 bar is at cont_end_min and must NOT buy
    bars_1600 = _make_breakout_bars(
        datetime(2026, 11, 19, 16, 0, tzinfo=KST), step_min=30, open_min=600, cont_end_min=960
    )
    act_1600, reason_1600, _ = kr.evaluate_bar(bars_1600, shares=0, entry_krw=0, peak_krw=0.0)
    assert (act_1600, reason_1600) == ("hold", "wait")


# ---------------------------------------------------------------------------
# 6. kr_intraday_pilot.observe() missed-bar peak_krw update & allow_decide=False
# ---------------------------------------------------------------------------

def test_kr_observe_updates_peak_across_missed_bars_and_respects_allow_decide():
    day = "2026-12-18"
    opening = datetime(2026, 12, 18, 9, 0, tzinfo=KST).astimezone(timezone.utc)
    cont_end = datetime(2026, 12, 18, 15, 20, tzinfo=KST).astimezone(timezone.utc)

    # Build 68 completed 30m bars ending at 11:30 KST on `day`.
    # Bar -4 = 10:00 (last recorded decision), Bar -3 = 10:30 (missed spike!), Bar -2 = 11:00 (missed), Bar -1 = 11:30.
    bar_t3 = datetime(2026, 12, 18, 11, 30, tzinfo=KST)
    bars = _make_breakout_bars(bar_t3, step_min=30, open_min=540, cont_end_min=900, n_warmup=67)
    # Overwrite the last 4 timestamps cleanly to today's 10:00, 10:30, 11:00, 11:30 KST
    recent_ts = [
        datetime(2026, 12, 18, 10, 0, tzinfo=KST),
        datetime(2026, 12, 18, 10, 30, tzinfo=KST),
        datetime(2026, 12, 18, 11, 0, tzinfo=KST),
        datetime(2026, 12, 18, 11, 30, tzinfo=KST),
    ]
    prior_ts = [datetime(2026, 12, 17, 14, 30, tzinfo=KST) - timedelta(minutes=30 * (64 - i)) for i in range(64)]
    all_ts = prior_ts + recent_ts
    rows = []
    for i, ts in enumerate(all_ts):
        o, h, l, c = 20000.0, 20200.0, 19900.0, 20100.0
        if ts == recent_ts[1]:  # 10:30 missed bar: high spikes to 22500
            o, h, l, c = 20100.0, 22500.0, 20100.0, 22000.0
        elif ts == recent_ts[2]:  # 11:00 missed bar
            o, h, l, c = 22000.0, 22100.0, 21700.0, 21900.0
        elif ts == recent_ts[3]:  # 11:30 current bar: stays above stops so position remains open
            o, h, l, c = 21900.0, 22000.0, 21700.0, 21850.0
        rows.append({
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": 1000.0,
            "day": ts.strftime("%Y-%m-%d"),
            "hhmm": ts.hour * 100 + ts.minute,
            "bar_end": (ts + timedelta(minutes=30)).isoformat(),
            "open_min": 540,
            "cont_end_min": 900,
        })
    bars = pd.DataFrame(rows, index=pd.DatetimeIndex(all_ts))

    now_utc = datetime(2026, 12, 18, 12, 1, tzinfo=KST).astimezone(timezone.utc)
    quote = {
        "symbol": "122630",
        "currency": "KRW",
        "lastPrice": 21850,
        "timestamp": (now_utc - timedelta(seconds=2)).isoformat(),
    }

    with closing(sqlite3.connect(":memory:")) as db:
        kr.init_schema(db)
        # Seed an open position recorded at 10:00 KST with peak_krw = 20200.0
        db.execute(
            "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                recent_ts[0].isoformat(), "122630", "30m", now_utc.isoformat(), now_utc.isoformat(),
                (recent_ts[0] + timedelta(minutes=30)).isoformat(),
                20100.0, 20000.0, 19900.0, 20050.0, 20000.0, 150.0,
                20100.0, "buy", "donch20_up", 400, 20100, 1400,
                1_958_600, 400, 20100, 20200.0,
            ),
        )
        db.commit()

        # First: allow_decide=False must NOT create a new decision, but DOES record a mark.
        ok, meta = kr.observe(
            db, "122630", "30m", quote, now_utc, opening, cont_end, bars, 0.0005, allow_decide=False
        )
        assert ok is True
        assert meta is None
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 1

        # Second: allow_decide=True processes 11:30 bar and updates peak_krw across missed 10:30/11:00 bars to 22500.0.
        ok2, meta2 = kr.observe(
            db, "122630", "30m", quote, now_utc, opening, cont_end, bars, 0.0005, allow_decide=True
        )
        assert ok2 is True
        assert meta2 is not None
        assert meta2["new_peak"] == 22500.0
        row = db.execute(
            "SELECT action, shares, peak_krw FROM decisions WHERE bar_ts=?",
            (recent_ts[3].isoformat(),),
        ).fetchone()
        assert row == ("hold", 400, 22500.0)


# ---------------------------------------------------------------------------
# 7. pilot_ctl.ensure_pilots() date validation, through_mismatch, restart=True
# ---------------------------------------------------------------------------

def test_pilot_ctl_ensure_pilots_validation_mismatch_and_restart(tmp_path, monkeypatch):
    # Invalid --through raises ValueError
    with pytest.raises(ValueError):
        pilot_ctl.ensure_pilots(["us"], through="2026-13-45", base_dir=tmp_path)

    us_folder = tmp_path / pilot_ctl.PILOTS["us"]["folder"]
    running_status = {
        "name": "us",
        "folder": str(us_folder),
        "alive": True,
        "pid": 4321,
        "through": "2026-12-20",
    }
    monkeypatch.setattr(pilot_ctl, "read_pilot_status", lambda name, base_dir=pilot_ctl.ROOT: dict(running_status))

    spawned = []

    def fake_spawn(cmd, folder, base_dir):
        spawned.append((cmd, folder, base_dir))
        return 9876

    # Running pilot with different `through` and restart=False -> through_mismatch, no spawn
    res_mismatch = pilot_ctl.ensure_pilots(
        ["us"], through="2026-12-31", base_dir=tmp_path, spawn_fn=fake_spawn, restart=False
    )
    assert res_mismatch == [{
        "name": "us",
        "action": "through_mismatch",
        "pid": 4321,
        "current_through": "2026-12-20",
        "requested_through": "2026-12-31",
    }]
    assert spawned == []

    # Running pilot with restart=True stops first, removes STOP file, and respawns with new through date
    stop_calls = []

    def fake_stop(names, base_dir=pilot_ctl.ROOT, wait=False, timeout=90.0):
        stop_calls.append((list(names), base_dir, wait))
        us_folder.mkdir(parents=True, exist_ok=True)
        (us_folder / "STOP").write_text("stop\n", encoding="ascii")
        return [{"name": n, "action": "stopped"} for n in names]

    monkeypatch.setattr(pilot_ctl, "stop_pilots", fake_stop)

    res_restart = pilot_ctl.ensure_pilots(
        ["us"], through="2026-12-31", base_dir=tmp_path, spawn_fn=fake_spawn, restart=True
    )
    assert stop_calls == [(["us"], tmp_path, True)]
    assert res_restart == [{"name": "us", "action": "started", "pid": 9876, "through": "2026-12-31"}]
    assert len(spawned) == 1
    assert "--through" in spawned[0][0] and "2026-12-31" in spawned[0][0]
    assert not (us_folder / "STOP").exists()


# ---------------------------------------------------------------------------
# 8. pilot_ctl._is_lock_held() with SQLite BEGIN EXCLUSIVE lock
# ---------------------------------------------------------------------------

def test_pilot_ctl_is_lock_held_sqlite_exclusive_lock(tmp_path):
    assert pilot_ctl._is_lock_held(tmp_path) is False

    lock_path = tmp_path / "runner.lock.sqlite"
    conn = sqlite3.connect(lock_path, timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        assert pilot_ctl._is_lock_held(tmp_path) is True

        conn.execute("ROLLBACK")
        assert pilot_ctl._is_lock_held(tmp_path) is False
    finally:
        conn.close()

    assert pilot_ctl._is_lock_held(tmp_path) is False


# ---------------------------------------------------------------------------
# 9. pilot_ctl.read_pilot_status() exposes as_of, age_seconds, stale, lock_held
# ---------------------------------------------------------------------------

def test_pilot_ctl_read_pilot_status_fresh_stale_and_lock_held(tmp_path, monkeypatch):
    # Avoid invoking OS process inspection / PowerShell in unit tests
    monkeypatch.setattr(pilot_ctl, "_pid_alive_os", lambda pid: False)
    monkeypatch.setattr(pilot_ctl, "is_pilot_running", lambda pid, script: False)

    us_folder = tmp_path / pilot_ctl.PILOTS["us"]["folder"]
    us_folder.mkdir(parents=True, exist_ok=True)

    # Fresh status, unlocked
    fresh_as_of = (datetime.now(timezone.utc) - timedelta(seconds=15)).isoformat()
    (us_folder / "status.json").write_text(
        json.dumps({
            "state": "waiting",
            "as_of": fresh_as_of,
            "pid": 1111,
            "through_us_date": "2026-12-31",
            "marked_equity_usd": 3050.0,
            "decisions": 2,
            "fills": 2,
        }),
        encoding="utf-8",
    )
    st_fresh = pilot_ctl.read_pilot_status("us", base_dir=tmp_path)
    assert st_fresh["as_of"] == fresh_as_of
    assert st_fresh["age_seconds"] is not None
    assert 0 <= st_fresh["age_seconds"] < 60
    assert st_fresh["stale"] is False
    assert st_fresh["lock_held"] is False

    # Stale status (>180s) + active exclusive lock on KR pilot using as_of_kst
    kr_folder = tmp_path / pilot_ctl.PILOTS["kr"]["folder"]
    kr_folder.mkdir(parents=True, exist_ok=True)
    stale_as_of = (datetime.now(KST) - timedelta(seconds=600)).isoformat(timespec="seconds")
    (kr_folder / "status.json").write_text(
        json.dumps({
            "state": "regular",
            "as_of_kst": stale_as_of,
            "pid": 2222,
            "through_kr_date": "2026-12-31",
            "marked_equity_krw": 10_100_000,
        }),
        encoding="utf-8",
    )
    conn = sqlite3.connect(kr_folder / "runner.lock.sqlite", timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        st_stale = pilot_ctl.read_pilot_status("kr", base_dir=tmp_path)
        assert st_stale["as_of"] == stale_as_of
        assert st_stale["age_seconds"] is not None
        assert st_stale["age_seconds"] >= 500
        assert st_stale["stale"] is True
        assert st_stale["lock_held"] is True
    finally:
        conn.execute("ROLLBACK")
        conn.close()
