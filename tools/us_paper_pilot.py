"""Backtest and forward-test TQQQ daily DCA + 60/20 band-regime strategy with Toss market data."""
import argparse
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from brokers import toss_api

SYMBOL = "TQQQ"
REGIME_SYMBOL = "QQQ"
CASH_SYMBOL = "SGOV"
SYMBOLS = (SYMBOL, REGIME_SYMBOL, CASH_SYMBOL)
ET = ZoneInfo("America/New_York")

DEFAULT_SEED_USD = 3000.0
DEFAULT_DAILY_USD = 7.0
DEFAULT_BULL_WEIGHT = 0.60
DEFAULT_BEAR_WEIGHT = 0.20
DEFAULT_BAND = 0.10
DEFAULT_SMA_BAND = 0.03


def stamp(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Missing time-zone offset")
    return dt


def positive_float(value) -> float:
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise ValueError("Invalid USD price")
    return num


def round_shares(value: float) -> float:
    return round(max(0.0, float(value)), 6)


def round_usd(value: float) -> float:
    return round(float(value), 4)


def save_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    payload = json.dumps(value, indent=2, default=str)
    try:
        temp.write_text(payload, encoding="utf-8")
        for attempt in range(5):
            try:
                temp.replace(path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) in (5, 32) and attempt < 4:
                    time.sleep(0.05)
                    continue
                raise
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _log_error(folder: Path, message: str) -> None:
    try:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with open(folder / "pilot.log", "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] {message.rstrip()}\n")
    except OSError:
        pass


def initialize_quotes() -> None:
    if not os.getenv("TOSS_APP_KEY") or not os.getenv("TOSS_APP_SECRET"):
        raise ValueError("Missing Toss market data credentials")
    # The isolated USD ledger needs the public quote client and its shared token cache only.
    session = config.session
    session.is_paper = session.is_toss = True
    session.mode, session.cano, session.auto_cano = "1", "PAPER", "PAPER"
    session.toss_acc_num, session.toss_account_seq = "", None
    session.toss_app_key = os.environ["TOSS_APP_KEY"]
    session.toss_app_secret = os.environ["TOSS_APP_SECRET"]


def bars_from_candles(raw: list) -> list:
    by_day = {}
    for row in raw:
        if row.get("currency") != "USD":
            raise ValueError("Expected USD candles")
        day = stamp(row["timestamp"]).astimezone(ET).date().isoformat()
        bar = (day, positive_float(row["openPrice"]), positive_float(row["closePrice"]))
        if day in by_day and by_day[day] != bar:
            raise ValueError("Inconsistent duplicate daily bar")
        by_day[day] = bar
    return sorted(by_day.values())


def fetch_raw_history(symbol: str, pages: int = 3, before: str = None) -> list:
    raw = []
    for _ in range(pages):
        page = toss_api.get_candles(symbol, "1d", 200, before=before, adjusted=True)
        batch = (page or {}).get("candles") or []
        if not batch:
            break
        raw.extend(batch)
        cursor = (page or {}).get("nextBefore") or min(row["timestamp"] for row in batch)
        if cursor == before:
            break
        before = cursor
    return raw


def fetch_daily_bars(symbol: str, pages: int = 3, before: str = None) -> list:
    return bars_from_candles(fetch_raw_history(symbol, pages=pages, before=before))


def compute_regime(qqq_bars: list, day: str, prior: str, sma_band: float = DEFAULT_SMA_BAND,
                   prev_regime: str = None, prev_session: str = None):
    """Causal QQQ 200-SMA +/-3% hysteresis state machine using completed bars strictly before `day`."""
    done = [b for b in qqq_bars if b[0] < day]
    if len(done) < 200 or done[-1][0] != prior:
        raise ValueError(f"Incomplete QQQ history or missing prior session {prior}")
    closes = [float(b[2]) for b in done]
    if prev_regime in ("bull", "bear"):
        bull = prev_regime == "bull"
        start_idx = len(closes) - 1
        if prev_session:
            for i in range(199, len(done)):
                if done[i][0] >= prev_session:
                    start_idx = i
                    break
        sma200 = sum(closes[-200:]) / 200.0
        for i in range(start_idx, len(closes)):
            sma200 = sum(closes[i - 199 : i + 1]) / 200.0
            c = closes[i]
            if bull and c < sma200 * (1.0 - sma_band):
                bull = False
            elif not bull and c > sma200 * (1.0 + sma_band):
                bull = True
        return ("bull" if bull else "bear"), round(closes[-1], 4), round(sma200, 4)
    if len(done) < 250:
        raise ValueError(f"Incomplete QQQ history or missing prior session {prior}")
    bull = True
    sma200 = 0.0
    for i in range(199, len(closes)):
        sma200 = sum(closes[i - 199 : i + 1]) / 200.0
        c = closes[i]
        if bull and c < sma200 * (1.0 - sma_band):
            bull = False
        elif not bull and c > sma200 * (1.0 + sma_band):
            bull = True
    return ("bull" if bull else "bear"), round(closes[-1], 4), round(sma200, 4)


def _buy_shares(cash: float, spend: float, px: float, slip: float, buy_rate: float):
    """Buy fractional USD ETF shares (6dp) without exceeding available `cash`."""
    spend = min(cash, max(0.0, float(spend)))
    if spend <= 1.0:
        return cash, 0.0, 0.0
    fill = px * (1.0 + slip)
    net = spend / (1.0 + buy_rate)
    fee = spend - net
    qty = round_shares(net / fill)
    if qty <= 0:
        return cash, 0.0, 0.0
    return max(0.0, cash - spend), qty, fee


def _sell_shares(sh: float, qty: float, px: float, slip: float, sell_rate: float):
    """Sell up to `sh` fractional shares (6dp) and return (new_sh, net_proceeds, fee, sold_qty)."""
    qty = min(sh, round_shares(qty))
    if qty <= 0:
        return sh, 0.0, 0.0, 0.0
    fill = px * (1.0 - slip)
    gross = qty * fill
    fee = gross * sell_rate
    return round_shares(sh - qty), max(0.0, gross - fee), fee, qty


def rebalance_step(
    cash_usd: float,
    tqqq_sh: float,
    sgov_sh: float,
    prev_regime,
    contributed_usd: float,
    *,
    regime: str,
    tqqq_px: float,
    sgov_px: float,
    seed_usd: float = DEFAULT_SEED_USD,
    daily_usd: float = DEFAULT_DAILY_USD,
    bull_weight: float = DEFAULT_BULL_WEIGHT,
    bear_weight: float = DEFAULT_BEAR_WEIGHT,
    band: float = DEFAULT_BAND,
    tqqq_slip: float = 0.001,
    sgov_slip: float = 0.0002,
):
    """Execute one US daily DCA + band-regime allocation step with zero lookahead."""
    tqqq_px = positive_float(tqqq_px)
    sgov_px = positive_float(sgov_px)
    buy_rate = float(config.OVERSEAS_BUY_FEE_RATE)
    sell_rate = float(config.OVERSEAS_SELL_FEE_RATE)

    is_first = contributed_usd <= 0
    inflow = (float(seed_usd) if is_first else 0.0) + float(daily_usd)
    cash = float(cash_usd) + inflow
    new_contributed = round_usd(float(contributed_usd) + inflow)

    t_sh = float(tqqq_sh)
    s_sh = float(sgov_sh)
    t_start, s_start = t_sh, s_sh

    eq_pre = cash + t_sh * tqqq_px + s_sh * sgov_px
    pre_w = (t_sh * tqqq_px) / eq_pre if eq_pre > 0 else 0.0
    target_w = float(bull_weight) if regime == "bull" else float(bear_weight)
    regime_changed = (
        prev_regime is not None
        and regime != prev_regime
        and float(bull_weight) != float(bear_weight)
    )
    need_rebal = is_first or regime_changed or (abs(pre_w - target_w) >= float(band))

    fees = 0.0
    sells_count = 0

    if need_rebal:
        if is_first:
            reason = "initial_alloc"
        elif regime_changed:
            reason = f"regime_flip_{regime}"
        elif pre_w < target_w:
            reason = "band_rebal_up"
        else:
            reason = "band_rebal_down"

        target_tqqq = eq_pre * target_w
        if t_sh * tqqq_px > target_tqqq + 1.0:
            excess = t_sh * tqqq_px - target_tqqq
            t_sh, proc, fee, sold_qty = _sell_shares(t_sh, excess / tqqq_px, tqqq_px, tqqq_slip, sell_rate)
            if sold_qty > 0:
                cash += proc
                fees += fee
                sells_count = 1

        need_tqqq = max(0.0, target_tqqq - t_sh * tqqq_px)
        if need_tqqq > cash + 1.0 and s_sh > 0:
            shortfall = (need_tqqq - cash) * (1.0 + buy_rate)
            s_fill = sgov_px * (1.0 - sgov_slip)
            s_sh, proc, fee, sold_qty = _sell_shares(
                s_sh, shortfall / (s_fill * (1.0 - sell_rate)), sgov_px, sgov_slip, sell_rate
            )
            if sold_qty > 0:
                cash += proc
                fees += fee
                sells_count = 1

        need_tqqq = max(0.0, target_tqqq - t_sh * tqqq_px)
        if need_tqqq > 1.0 and cash > 1.0:
            cash, qty, fee = _buy_shares(cash, need_tqqq * (1.0 + buy_rate), tqqq_px, tqqq_slip, buy_rate)
            t_sh = round_shares(t_sh + qty)
            fees += fee

        if cash > 1.0:
            cash, qty, fee = _buy_shares(cash, cash, sgov_px, sgov_slip, buy_rate)
            s_sh = round_shares(s_sh + qty)
            fees += fee
    else:
        if pre_w < target_w:
            reason = "daily_dca_tqqq"
            cash, qty, fee = _buy_shares(cash, cash, tqqq_px, tqqq_slip, buy_rate)
            t_sh = round_shares(t_sh + qty)
            fees += fee
        else:
            reason = "daily_dca_sgov"
            cash, qty, fee = _buy_shares(cash, cash, sgov_px, sgov_slip, buy_rate)
            s_sh = round_shares(s_sh + qty)
            fees += fee

    return {
        "cash_usd": round_usd(max(0.0, cash)),
        "tqqq_shares": round_shares(t_sh),
        "sgov_shares": round_shares(s_sh),
        "tqqq_delta": round_shares(t_sh - t_start) if t_sh >= t_start else -round_shares(t_start - t_sh),
        "sgov_delta": round_shares(s_sh - s_start) if s_sh >= s_start else -round_shares(s_start - s_sh),
        "fee_usd": round_usd(fees),
        "inflow_usd": round_usd(inflow),
        "contributed_usd": new_contributed,
        "pre_weight": round(pre_w, 6),
        "target_weight": round(target_w, 4),
        "reason": reason,
        "sells_count": sells_count,
    }


def study(tqqq_bars: list, qqq_bars: list, sgov_bars: list, through: str, seed_usd: float, daily_usd: float):
    t_map = {d: (o, c) for d, o, c in tqqq_bars if d <= through}
    q_map = {d: (o, c) for d, o, c in qqq_bars if d <= through}
    s_map = {d: (o, c) for d, o, c in sgov_bars if d <= through}
    common = sorted(set(t_map) & set(q_map) & set(s_map))
    if len(common) < 502 or common[-1] != through:
        raise ValueError(f"Need >= 250 warmup + 252 evaluation sessions through {through} (got {len(common)})")
    q_aligned = [(d, q_map[d][0], q_map[d][1]) for d in common]
    eval_start = len(common) - 252

    arms = {
        "combo_60_20": (0.60, 0.20, 0.10),
        "band_60_40": (0.60, 0.60, 0.10),
        "pure_tqqq_dca": (1.00, 1.00, 9.99),
    }
    scenarios = {}
    for arm_name, (w_bull, w_bear, band) in arms.items():
        cash = t_sh = s_sh = contributed = peak = mdd = total_fees = 0.0
        prev_regime = None
        sells = flips = 0
        trades = []
        for idx in range(eval_start, len(common)):
            day, prior = common[idx], common[idx - 1]
            regime, _, _ = compute_regime(q_aligned, day, prior)
            if prev_regime is not None and regime != prev_regime:
                flips += 1
            step = rebalance_step(
                cash, t_sh, s_sh, prev_regime, contributed,
                regime=regime, tqqq_px=t_map[day][0], sgov_px=s_map[day][0],
                seed_usd=seed_usd, daily_usd=daily_usd,
                bull_weight=w_bull, bear_weight=w_bear, band=band,
            )
            cash, t_sh, s_sh = step["cash_usd"], step["tqqq_shares"], step["sgov_shares"]
            contributed = step["contributed_usd"]
            total_fees += step["fee_usd"]
            sells += step["sells_count"]
            prev_regime = regime
            eq = cash + t_sh * t_map[day][1] + s_sh * s_map[day][1]
            peak = max(peak, eq)
            if peak > 0:
                mdd = min(mdd, 100.0 * (eq / peak - 1.0))
            if step["reason"] in ("initial_alloc", "regime_flip_bull", "regime_flip_bear", "band_rebal_up", "band_rebal_down"):
                trades.append({
                    "day": day, "prior": prior, "regime": regime, "reason": step["reason"],
                    "tqqq_delta": step["tqqq_delta"], "sgov_delta": step["sgov_delta"],
                    "fee_usd": step["fee_usd"], "equity_usd": round(eq, 2),
                })
        scenarios[arm_name] = {
            "contributed_usd": round(contributed, 2),
            "ending_usd": round(eq, 2),
            "return_pct": round(100.0 * (eq / contributed - 1.0), 2),
            "mdd_pct": round(mdd, 2),
            "sells": sells,
            "regime_flips": flips,
            "fees_usd": round(total_fees, 2),
            "final_tqqq_shares": t_sh,
            "final_sgov_shares": s_sh,
            "trades": trades,
        }
    return {
        "symbol": SYMBOL,
        "regime_indicator": REGIME_SYMBOL,
        "cash_etf": CASH_SYMBOL,
        "seed_usd": seed_usd,
        "daily_usd": daily_usd,
        "start": common[eval_start],
        "end": through,
        "sessions": 252,
        "buy_fee_rate": config.OVERSEAS_BUY_FEE_RATE,
        "sell_fee_rate": config.OVERSEAS_SELL_FEE_RATE,
        "method": "Causal QQQ 200-SMA +/-3% hysteresis (60% bull / 20% bear TQQQ, SGOV defensive) with +/-10%p band "
                  "rebalancing and tax-efficient daily DCA routing. Fractional 6dp shares, Toss adjusted daily opens.",
        "scenarios": scenarios,
    }


def backtest(folder: Path, through: date, seed_usd: float, daily_usd: float) -> None:
    if through >= datetime.now(ET).date():
        raise ValueError("Choose a fully completed historical session before today")
    snapshots = {}
    need_init = False
    for sym in SYMBOLS:
        snap = folder / f"{sym}-through-{through}.json"
        if snap.is_file():
            snapshots[sym] = json.loads(snap.read_text(encoding="utf-8"))
        else:
            need_init = True
    if need_init:
        initialize_quotes()
        until = datetime.combine(through + timedelta(days=1), datetime.min.time(), tzinfo=ET).isoformat()
        for sym in SYMBOLS:
            if sym not in snapshots:
                snapshots[sym] = fetch_raw_history(sym, pages=3, before=until)
    report = study(
        bars_from_candles(snapshots[SYMBOL]),
        bars_from_candles(snapshots[REGIME_SYMBOL]),
        bars_from_candles(snapshots[CASH_SYMBOL]),
        through.isoformat(),
        seed_usd,
        daily_usd,
    )
    for sym, raw in snapshots.items():
        snap = folder / f"{sym}-through-{through}.json"
        if not snap.exists():
            save_json(snap, raw)
    save_json(folder / "backtest.json", report)
    print(json.dumps({k: {p: v for p, v in arm.items() if p != "trades"} for k, arm in report["scenarios"].items()}))


def schema(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS decisions (
        session TEXT PRIMARY KEY,
        observed_at TEXT NOT NULL,
        quote_at TEXT NOT NULL,
        prior_session TEXT NOT NULL,
        regime TEXT NOT NULL CHECK(regime IN ('bull', 'bear')),
        qqq_close REAL NOT NULL,
        qqq_sma200 REAL NOT NULL,
        target_weight REAL NOT NULL,
        pre_weight REAL NOT NULL,
        reason TEXT NOT NULL,
        tqqq_px REAL NOT NULL,
        sgov_px REAL NOT NULL,
        tqqq_delta REAL NOT NULL,
        sgov_delta REAL NOT NULL,
        fee_usd REAL NOT NULL,
        inflow_usd REAL NOT NULL,
        contributed_usd REAL NOT NULL,
        cash_usd REAL NOT NULL CHECK(cash_usd >= 0),
        tqqq_shares REAL NOT NULL CHECK(tqqq_shares >= 0),
        sgov_shares REAL NOT NULL CHECK(sgov_shares >= 0),
        equity_usd REAL NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS marks (
        session TEXT PRIMARY KEY,
        quote_at TEXT NOT NULL,
        tqqq_px REAL NOT NULL,
        sgov_px REAL NOT NULL,
        qqq_px REAL NOT NULL,
        cash_usd REAL NOT NULL,
        tqqq_shares REAL NOT NULL,
        sgov_shares REAL NOT NULL,
        contributed_usd REAL NOT NULL,
        equity_usd REAL NOT NULL
    )""")


def balance(db: sqlite3.Connection):
    row = db.execute(
        "SELECT cash_usd, tqqq_shares, sgov_shares, regime, contributed_usd "
        "FROM decisions ORDER BY session DESC LIMIT 1"
    ).fetchone()
    return (float(row[0]), float(row[1]), float(row[2]), str(row[3]), float(row[4])) if row else (0.0, 0.0, 0.0, None, 0.0)


def observe(
    db: sqlite3.Connection,
    quotes_by_sym: dict,
    now: datetime,
    day: str,
    prior: str,
    opening: datetime,
    closing: datetime,
    qqq_bars: list,
    *,
    seed_usd: float = DEFAULT_SEED_USD,
    daily_usd: float = DEFAULT_DAILY_USD,
    bull_weight: float = DEFAULT_BULL_WEIGHT,
    bear_weight: float = DEFAULT_BEAR_WEIGHT,
    band: float = DEFAULT_BAND,
) -> bool:
    if not set(SYMBOLS) <= set(quotes_by_sym):
        return False
    parsed = {}
    qts = []
    for sym in SYMBOLS:
        q = quotes_by_sym[sym]
        if q.get("symbol") != sym or q.get("currency") != "USD":
            raise ValueError(f"Expected {sym} USD quote")
        qt = stamp(q["timestamp"])
        if not (opening <= qt < closing and opening <= now < closing and -5 <= (now - qt).total_seconds() <= 180):
            return False
        parsed[sym] = positive_float(q["lastPrice"])
        qts.append(qt)

    latest_qt = max(qts).astimezone(timezone.utc).isoformat()
    tqqq_px, sgov_px, qqq_px = parsed[SYMBOL], parsed[CASH_SYMBOL], parsed[REGIME_SYMBOL]
    # Toss US fractional/amount orders cut off 1 hour before regular close.
    fractional_open = opening <= now < (closing - timedelta(hours=1))

    with db:
        db.execute("BEGIN IMMEDIATE")
        cash, t_sh, s_sh, prev_regime, contributed = balance(db)
        if fractional_open and not db.execute("SELECT 1 FROM decisions WHERE session=?", (day,)).fetchone():
            last_ses_row = db.execute("SELECT session FROM decisions ORDER BY session DESC LIMIT 1").fetchone()
            last_ses = str(last_ses_row[0]) if last_ses_row else None
            regime, qqq_c, qqq_sma = compute_regime(
                qqq_bars, day, prior, prev_regime=prev_regime, prev_session=last_ses
            )
            step = rebalance_step(
                cash, t_sh, s_sh, prev_regime, contributed,
                regime=regime, tqqq_px=tqqq_px, sgov_px=sgov_px,
                seed_usd=seed_usd, daily_usd=daily_usd,
                bull_weight=bull_weight, bear_weight=bear_weight, band=band,
            )
            cash, t_sh, s_sh = step["cash_usd"], step["tqqq_shares"], step["sgov_shares"]
            contributed = step["contributed_usd"]
            eq = round_usd(cash + t_sh * tqqq_px + s_sh * sgov_px)
            db.execute(
                "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    day, now.isoformat(), latest_qt, prior, regime, qqq_c, qqq_sma,
                    step["target_weight"], step["pre_weight"], step["reason"],
                    tqqq_px, sgov_px, step["tqqq_delta"], step["sgov_delta"],
                    step["fee_usd"], step["inflow_usd"], contributed, cash, t_sh, s_sh, eq,
                ),
            )
        eq = round_usd(cash + t_sh * tqqq_px + s_sh * sgov_px)
        db.execute(
            """INSERT INTO marks VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(session) DO UPDATE SET quote_at=excluded.quote_at,
               tqqq_px=excluded.tqqq_px, sgov_px=excluded.sgov_px, qqq_px=excluded.qqq_px,
               cash_usd=excluded.cash_usd, tqqq_shares=excluded.tqqq_shares, sgov_shares=excluded.sgov_shares,
               contributed_usd=excluded.contributed_usd, equity_usd=excluded.equity_usd
               WHERE excluded.quote_at >= marks.quote_at""",
            (day, latest_qt, tqqq_px, sgov_px, qqq_px, cash, t_sh, s_sh, contributed, eq),
        )
    return True


@contextmanager
def run_lock(folder: Path):
    # Separate SQLite lock file works on Windows while allowing readers to inspect the USD ledger.
    with closing(sqlite3.connect(folder / "runner.lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        try:
            yield
        finally:
            try:
                lock.rollback()
            except sqlite3.Error:
                pass


def run(folder: Path, until: date, seed_usd: float, daily_usd: float,
        bull_weight: float, bear_weight: float, band: float) -> None:
    initialize_quotes()
    with run_lock(folder), closing(sqlite3.connect(folder / "usd-dca-paper.sqlite", timeout=10)) as db:
        schema(db)
        loaded_day, calendar, qqq_bars = None, {}, []
        regime_info = None
        while True:
            now = datetime.now(timezone.utc)
            day = now.astimezone(ET).date().isoformat()
            state, error = "waiting", None
            try:
                if (folder / "STOP").exists() or day > until.isoformat():
                    state = "stopped" if (folder / "STOP").exists() else "finished"
                else:
                    if day != loaded_day:
                        cal = toss_api.get_market_calendar("US", day)
                        if cal["today"]["date"] != day:
                            raise ValueError("Unexpected US calendar date")
                        calendar, loaded_day, qqq_bars, regime_info = cal, day, [], None
                    regular = (calendar.get("today") or {}).get("regularMarket")
                    if regular:
                        prior = calendar["previousBusinessDay"]["date"]
                        if not qqq_bars:
                            _, _, _, last_reg_db, _ = balance(db)
                            last_ses_row = db.execute("SELECT session FROM decisions ORDER BY session DESC LIMIT 1").fetchone()
                            last_ses_db = str(last_ses_row[0]) if last_ses_row else None
                            fetch_pages = 3 if last_reg_db is None else 2
                            fetched = fetch_daily_bars(REGIME_SYMBOL, pages=fetch_pages)
                            regime, qqq_c, qqq_sma = compute_regime(
                                fetched, day, prior, prev_regime=last_reg_db, prev_session=last_ses_db
                            )
                            qqq_bars = fetched
                            regime_info = {
                                "prior_session": prior,
                                "regime": regime,
                                "qqq_close": qqq_c,
                                "qqq_sma200": qqq_sma,
                                "target_weight_pct": round(
                                    (bull_weight if regime == "bull" else bear_weight) * 100.0, 1
                                ),
                            }
                        opening, closing_dt = stamp(regular["startTime"]), stamp(regular["endTime"])
                        if now >= closing_dt and day == until.isoformat():
                            state = "finished"
                        elif opening <= now < closing_dt:
                            rows = toss_api.get_prices(list(SYMBOLS)) or []
                            quotes_by_sym = {r["symbol"]: r for r in rows if isinstance(r, dict) and "symbol" in r}
                            received = observe(
                                db, quotes_by_sym, datetime.now(timezone.utc), day, prior,
                                opening, closing_dt, qqq_bars,
                                seed_usd=seed_usd, daily_usd=daily_usd,
                                bull_weight=bull_weight, bear_weight=bear_weight, band=band,
                            )
                            state = "regular" if received else "waiting_for_fresh_quote"
            except (toss_api.TossApiError, ValueError, KeyError, OSError, ArithmeticError, sqlite3.Error) as exc:
                state = "retrying"
                detail = exc.code if isinstance(exc, toss_api.TossApiError) else str(exc)[:160]
                error = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
                _log_error(folder, error)
            except Exception as exc:
                state = "retrying"
                error = f"{type(exc).__name__}: {str(exc)[:160]}"
                _log_error(folder, f"UNHANDLED {error}\n{traceback.format_exc()}")

            try:
                cash, t_sh, s_sh, last_reg, contributed = balance(db)
                mark = db.execute(
                    "SELECT session, quote_at, tqqq_px, sgov_px, qqq_px, equity_usd "
                    "FROM marks ORDER BY session DESC LIMIT 1"
                ).fetchone()
                decisions_cnt = db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
                fills_cnt = db.execute("SELECT COUNT(*) FROM decisions WHERE tqqq_delta!=0 OR sgov_delta!=0").fetchone()[0]
                save_json(folder / "status.json", {
                    "state": state,
                    "as_of": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(),
                    "through_us_date": str(until),
                    "session": day,
                    "strategy": f"DCA+Combo({int(bull_weight*100)}/{int(bear_weight*100)},band={int(band*100)}%,QQQ200SMA)",
                    "currency": "USD",
                    "seed_usd": seed_usd,
                    "daily_usd": daily_usd,
                    "bull_weight_pct": round(bull_weight * 100.0, 1),
                    "bear_weight_pct": round(bear_weight * 100.0, 1),
                    "band_pct": round(band * 100.0, 1),
                    "prior_session": regime_info["prior_session"] if regime_info else None,
                    "regime": (regime_info["regime"] if regime_info else last_reg),
                    "qqq_close": regime_info["qqq_close"] if regime_info else None,
                    "qqq_sma200": regime_info["qqq_sma200"] if regime_info else None,
                    "target_weight_pct": regime_info["target_weight_pct"] if regime_info else None,
                    "contributed_usd": round(contributed, 2),
                    "cash_usd": round(cash, 2),
                    "tqqq_shares": t_sh,
                    "sgov_shares": s_sh,
                    "marked_equity_usd": round(mark[5], 2) if mark else round(contributed, 2),
                    "last_mark": dict(zip(("session", "quote_at", "tqqq_px", "sgov_px", "qqq_px", "equity_usd"), mark)) if mark else None,
                    "decisions": decisions_cnt,
                    "fills": fills_cnt,
                    "error": error,
                })
            except Exception as status_exc:
                _log_error(folder, f"STATUS_WRITE_ERROR {type(status_exc).__name__}: {status_exc}")
            if state in ("finished", "stopped"):
                return
            time.sleep(60 if state == "waiting" else 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backtest", "forward"))
    parser.add_argument("--folder", type=Path, required=True, help="Dedicated TQQQ DCA study directory")
    parser.add_argument("--through", type=date.fromisoformat, required=True, help="Last US session (YYYY-MM-DD)")
    parser.add_argument("--seed-usd", type=float, default=DEFAULT_SEED_USD)
    parser.add_argument("--daily-usd", type=float, default=DEFAULT_DAILY_USD)
    parser.add_argument("--bull-weight", type=float, default=DEFAULT_BULL_WEIGHT)
    parser.add_argument("--bear-weight", type=float, default=DEFAULT_BEAR_WEIGHT)
    parser.add_argument("--band", type=float, default=DEFAULT_BAND)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.action == "backtest":
        backtest(args.folder, args.through, args.seed_usd, args.daily_usd)
    else:
        run(args.folder, args.through, args.seed_usd, args.daily_usd,
            args.bull_weight, args.bear_weight, args.band)
