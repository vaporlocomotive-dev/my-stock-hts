"""Fast intraday chart paper pilot for domestic ETF (KODEX Leverage 122630) using public Toss market data."""
import argparse
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api
import config
from brokers import toss_api
from core import utils

KST = ZoneInfo("Asia/Seoul")
DEFAULT_SYMBOL = "122630"
SEED_KRW = 10_000_000
ETF_FEE_RATE = config.BUY_FEE_RATE  # Domestic ETF: 0.0177% commission per side, no stock transaction tax
VALID_TIMEFRAMES = {"15m": 15, "30m": 30, "60m": 60}
HISTORY_PAGES = {"15m": 12, "30m": 20, "60m": 38}


def stamp(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Missing time-zone offset")
    return dt


def positive_price(value) -> float:
    num = float(value)
    if not (num > 0) or num != num or num == float("inf"):
        raise ValueError("Invalid KRW price")
    return num


def save_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str)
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
        ts = datetime.now(KST).isoformat(timespec="seconds")
        with open(folder / "pilot.log", "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] {message.rstrip()}\n")
    except OSError:
        pass


def _krx_session_bounds_for_day(day_str: str, step: int) -> tuple[int, int]:
    """Return (open_min, cont_end_min) in KST minutes from midnight, accounting for CSAT/New Year shifts."""
    compact = day_str.replace("-", "")[:8]
    try:
        open_shift, close_shift = api.krx_session_shift(compact)
    except Exception:
        open_shift, close_shift = 0, 0
    open_min = 9 * 60 + int(open_shift or 0)
    cont_end_min = (15 * 60 + (15 if step == 15 else 0)) + int(close_shift or 0)
    return open_min, cont_end_min


def initialize_quotes() -> None:
    if not os.getenv("TOSS_APP_KEY") or not os.getenv("TOSS_APP_SECRET"):
        raise ValueError("Missing Toss market data credentials")
    # Public quote client only; reuse shared json/token_cache.json without touching root DB/JSON state.
    session = config.session
    session.is_paper = session.is_toss = True
    session.mode, session.cano, session.auto_cano = "1", "PAPER", "PAPER"
    session.toss_acc_num, session.toss_account_seq = "", None
    session.toss_app_key = os.environ["TOSS_APP_KEY"]
    session.toss_app_secret = os.environ["TOSS_APP_SECRET"]


def fetch_1m_history(symbol: str, pages: int, timeframe: str = None, now_utc: datetime = None) -> list:
    raw, before = [], None
    max_pages = max(pages * 2, 60) if (timeframe and now_utc) else pages
    fetched = 0
    while fetched < max_pages:
        page = toss_api.get_candles(symbol, "1m", 200, before=before, adjusted=True)
        batch = (page or {}).get("candles") or []
        fetched += 1
        if not batch:
            break
        raw.extend(batch)
        if fetched >= pages:
            if not (timeframe and now_utc):
                break
            if len(build_completed_bars(raw, timeframe, now_utc)) >= 65:
                break
        cursor = (page or {}).get("nextBefore") or min(batch, key=lambda r: stamp(r["timestamp"]))["timestamp"]
        if cursor == before:
            break
        before = cursor
    return raw


def build_completed_bars(raw: list, timeframe: str, now_utc: datetime) -> pd.DataFrame:
    """Resample Toss end-of-minute 1m candles into strictly completed KRX continuous-session bars."""
    step = VALID_TIMEFRAMES[timeframe]
    rows = []
    for row in raw:
        if row.get("currency") and row["currency"] != "KRW":
            raise ValueError("Expected KRW candles")
        # Toss 1m timestamps mark the end of each minute (09:01 = 09:00..09:01); shift -1m to start-of-minute.
        dt_kst = stamp(row["timestamp"]).astimezone(KST) - timedelta(minutes=1)
        rows.append((
            dt_kst,
            positive_price(row["openPrice"]),
            positive_price(row["highPrice"]),
            positive_price(row["lowPrice"]),
            positive_price(row["closePrice"]),
            max(0.0, float(row.get("volume") or 0.0)),
        ))
    if not rows:
        return pd.DataFrame()
    df1 = (
        pd.DataFrame(rows, columns=["dt", "open", "high", "low", "close", "volume"])
        .drop_duplicates("dt", keep="last")
        .set_index("dt")
        .sort_index()
    )
    day_keys = df1.index.strftime("%Y-%m-%d")
    bounds_cache = {d: _krx_session_bounds_for_day(d, step) for d in set(day_keys)}
    mins = df1.index.hour * 60 + df1.index.minute
    open_mins = pd.Series([bounds_cache[d][0] for d in day_keys], index=df1.index)
    end_mins = pd.Series([bounds_cache[d][1] for d in day_keys], index=df1.index)
    df1 = df1[(mins >= open_mins) & (mins < end_mins)]
    if df1.empty:
        return pd.DataFrame()
    latest_1m_ts = df1.index.max()
    bars = df1.resample(f"{step}min", label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
    ).dropna()
    # Strictly exclude any in-progress bar whose end timestamp exceeds current wall clock.
    bar_ends = bars.index + pd.Timedelta(minutes=step)
    now_kst = now_utc.astimezone(KST)
    bars = bars[bar_ends <= now_kst].copy()
    if bars.empty:
        bars.attrs["latest_1m_ts"] = latest_1m_ts
        return bars
    bars["day"] = bars.index.strftime("%Y-%m-%d")
    bars["hhmm"] = bars.index.hour * 100 + bars.index.minute
    bars["bar_end"] = (bars.index + pd.Timedelta(minutes=step)).map(lambda x: x.isoformat())
    bars["open_min"] = [bounds_cache[d][0] for d in bars["day"]]
    bars["cont_end_min"] = [bounds_cache[d][1] for d in bars["day"]]
    bars.attrs["latest_1m_ts"] = latest_1m_ts
    return bars


def compute_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    d = bars.copy()
    close, high, low = d["close"], d["high"], d["low"]
    d["ema20"] = close.ewm(span=20, adjust=False).mean()
    d["ema60"] = close.ewm(span=60, adjust=False).mean()
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    d["hh20"] = high.shift(1).rolling(20).max()
    d["ll10"] = low.shift(1).rolling(10).min()
    return d


def evaluate_bar(bars: pd.DataFrame, shares: int, entry_krw: int, peak_krw: float):
    """Evaluate strictly causal Donchian(20,10) + EMA20>EMA60 + ATR3.0 trail + -3.5% stop on latest completed bar."""
    if len(bars) < 65:
        raise ValueError(f"Insufficient intraday warmup bars: {len(bars)} < 65")
    d = compute_indicators(bars)
    r = d.iloc[-1]
    if pd.isna(r["hh20"]) or pd.isna(r["ll10"]) or pd.isna(r["atr14"]):
        raise ValueError("Indicator warmup incomplete")

    new_peak = max(float(peak_krw), float(r["high"])) if shares > 0 else 0.0
    action, reason = "hold", "wait"
    if shares == 0:
        bar_ts_dt = d.index[-1]
        bar_min = bar_ts_dt.hour * 60 + bar_ts_dt.minute
        open_min = int(r["open_min"]) if "open_min" in d.columns else 9 * 60
        cont_end_min = int(r["cont_end_min"]) if "cont_end_min" in d.columns else 15 * 60
        if (open_min + 15) <= bar_min < cont_end_min and float(r["close"]) > float(r["hh20"]) and float(r["ema20"]) > float(r["ema60"]):
            action, reason = "buy", "donch20_up"
    else:
        hard_stop = entry_krw * 0.965
        atr_stop = new_peak - 3.0 * float(r["atr14"])
        if float(r["close"]) < hard_stop:
            action, reason = "sell", "hard_stop"
        elif float(r["close"]) < atr_stop:
            action, reason = "sell", "atr_trail"
        elif float(r["close"]) < float(r["ll10"]):
            action, reason = "sell", "donch10_dn"
    meta = {
        "bar_ts": d.index[-1].isoformat(),
        "bar_end": str(r["bar_end"]),
        "day": str(r["day"]),
        "hhmm": int(r["hhmm"]),
        "bar_close": float(r["close"]),
        "bar_high": float(r["high"]),
        "hh20": float(r["hh20"]),
        "ll10": float(r["ll10"]),
        "ema20": round(float(r["ema20"]), 2),
        "ema60": round(float(r["ema60"]), 2),
        "atr14": round(float(r["atr14"]), 2),
        "new_peak": round(new_peak, 2),
    }
    return action, reason, meta


def fill_price_krw(quote_price: float, side: str, slippage: float) -> int:
    adj = quote_price * (1.0 + slippage) if side == "buy" else quote_price * (1.0 - slippage)
    ticked = utils.adjust_to_tick(adj, is_overseas=False, is_etf=True)
    px = int(ticked or round(adj))
    if px <= 0:
        raise ValueError("Invalid ETF fill price")
    return px


def execute_order(cash: int, shares: int, entry_krw: int, peak_krw: float, action: str, quote_price: float, slippage: float):
    if action == "buy" and shares == 0:
        px = fill_price_krw(quote_price, "buy", slippage)
        qty = cash // px
        while qty > 0 and qty * px + int(qty * px * ETF_FEE_RATE) > cash:
            qty -= 1
        if qty <= 0:
            return cash, 0, 0, 0.0, 0, 0, 0
        fee = int(qty * px * ETF_FEE_RATE)
        return cash - qty * px - fee, qty, px, float(px), qty, px, fee
    if action == "sell" and shares > 0:
        px = fill_price_krw(quote_price, "sell", slippage)
        fee = int(shares * px * ETF_FEE_RATE)
        return cash + shares * px - fee, 0, 0, 0.0, -shares, px, fee
    return cash, shares, entry_krw, peak_krw, 0, 0, 0


def init_schema(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS decisions (
        bar_ts TEXT PRIMARY KEY, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
        observed_at TEXT NOT NULL, quote_at TEXT NOT NULL, bar_end TEXT NOT NULL,
        bar_close REAL NOT NULL, hh20 REAL NOT NULL, ll10 REAL NOT NULL,
        ema20 REAL NOT NULL, ema60 REAL NOT NULL, atr14 REAL NOT NULL,
        quote_krw REAL NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL,
        delta INTEGER NOT NULL, fill_krw INTEGER NOT NULL, fee_krw INTEGER NOT NULL,
        cash_krw INTEGER NOT NULL CHECK(cash_krw>=0),
        shares INTEGER NOT NULL CHECK(shares>=0),
        entry_krw INTEGER NOT NULL CHECK(entry_krw>=0),
        peak_krw REAL NOT NULL CHECK(peak_krw>=0))""")
    db.execute("""CREATE TABLE IF NOT EXISTS marks (
        day TEXT PRIMARY KEY, quote_at TEXT NOT NULL, price_krw REAL NOT NULL,
        cash_krw INTEGER NOT NULL, shares INTEGER NOT NULL, equity_krw INTEGER NOT NULL)""")


def load_account(db: sqlite3.Connection):
    row = db.execute(
        "SELECT cash_krw, shares, entry_krw, peak_krw FROM decisions ORDER BY bar_ts DESC LIMIT 1"
    ).fetchone()
    return (int(row[0]), int(row[1]), int(row[2]), float(row[3])) if row else (SEED_KRW, 0, 0, 0.0)


def observe(db: sqlite3.Connection, symbol: str, timeframe: str, quote: dict, now_utc: datetime,
            opening: datetime, continuous_end: datetime, bars: pd.DataFrame, slippage: float,
            allow_decide: bool = True):
    if quote.get("symbol") != symbol or (quote.get("currency") and quote.get("currency") != "KRW"):
        raise ValueError(f"Expected {symbol} KRW quote")
    qt = stamp(quote["timestamp"])
    # Allow up to 5s negative skew when local clock lags slightly behind Toss quote timestamps.
    if not (opening <= qt < continuous_end and opening <= now_utc < continuous_end and -5 <= (now_utc - qt).total_seconds() <= 90):
        return False, None
    px = positive_price(quote["lastPrice"])
    day = now_utc.astimezone(KST).date().isoformat()
    latest_meta = None
    with db:
        db.execute("BEGIN IMMEDIATE")
        cash, shares, entry_krw, peak_krw = load_account(db)
        if allow_decide and not bars.empty and len(bars) >= 65:
            bar_ts = bars.index[-1].isoformat()
            bar_day = str(bars.iloc[-1]["day"])
            last_row = db.execute("SELECT bar_ts FROM decisions ORDER BY bar_ts DESC LIMIT 1").fetchone()
            last_bar_ts = str(last_row[0]) if last_row else None
            # Decide at most once per completed bar, and only for bars completed during today's session.
            if bar_day == day and not db.execute("SELECT 1 FROM decisions WHERE bar_ts=?", (bar_ts,)).fetchone():
                if shares > 0 and last_bar_ts:
                    missed_highs = [
                        float(row["high"])
                        for ts, row in bars.iterrows()
                        if last_bar_ts < ts.isoformat() < bar_ts
                    ]
                    if missed_highs:
                        peak_krw = max(peak_krw, max(missed_highs))
                action, reason, latest_meta = evaluate_bar(bars, shares, entry_krw, peak_krw)
                peak_after_bar = latest_meta["new_peak"]
                cash, shares, entry_krw, peak_krw, delta, fill_px, fee = execute_order(
                    cash, shares, entry_krw, peak_after_bar, action, px, slippage
                )
                db.execute(
                    "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (bar_ts, symbol, timeframe, now_utc.isoformat(), qt.isoformat(), latest_meta["bar_end"],
                     latest_meta["bar_close"], latest_meta["hh20"], latest_meta["ll10"],
                     latest_meta["ema20"], latest_meta["ema60"], latest_meta["atr14"],
                     px, action, reason, delta, fill_px, fee, cash, shares, entry_krw, peak_krw),
                )
        db.execute("""INSERT INTO marks VALUES (?,?,?,?,?,?)
            ON CONFLICT(day) DO UPDATE SET quote_at=excluded.quote_at, price_krw=excluded.price_krw,
            cash_krw=excluded.cash_krw, shares=excluded.shares, equity_krw=excluded.equity_krw
            WHERE excluded.quote_at>=marks.quote_at""",
                   (day, qt.astimezone(timezone.utc).isoformat(), px, cash, shares, int(round(cash + shares * px))))
    return True, latest_meta


@contextmanager
def run_lock(folder: Path):
    # Separate SQLite lock file works reliably on Windows (where fcntl is unavailable) while keeping ledger readable.
    with closing(sqlite3.connect(folder / "runner.lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        try:
            yield
        finally:
            try:
                lock.rollback()
            except sqlite3.Error:
                pass


def regular_window(calendar: dict, expected_day: str):
    today = calendar.get("today") or {}
    if today.get("date") != expected_day:
        raise ValueError(f"Unexpected KR calendar date: {today.get('date')} != {expected_day}")
    reg = (today.get("integrated") or {}).get("regularMarket")
    if not reg:
        return None
    opening = stamp(reg["startTime"])
    closing = stamp(reg["endTime"])
    cont_end = stamp(reg["singlePriceAuctionStartTime"]) if reg.get("singlePriceAuctionStartTime") else closing - timedelta(minutes=10)
    return opening, cont_end, closing


def run(folder: Path, symbol: str, timeframe: str, until: date, slippage: float) -> None:
    initialize_quotes()
    step = VALID_TIMEFRAMES[timeframe]
    pages = HISTORY_PAGES[timeframe]
    with run_lock(folder), closing(sqlite3.connect(folder / "kr-intraday-paper.sqlite", timeout=10)) as db:
        init_schema(db)
        loaded_day, calendar = None, {}
        bars, last_bar_refresh_slot = pd.DataFrame(), None
        last_dec = db.execute(
            "SELECT bar_ts, bar_end, bar_close, hh20, ll10, ema20, ema60, atr14, peak_krw "
            "FROM decisions ORDER BY bar_ts DESC LIMIT 1"
        ).fetchone()
        last_signal = (
            dict(zip(("bar_ts", "bar_end", "bar_close", "hh20", "ll10", "ema20", "ema60", "atr14", "new_peak"), last_dec))
            if last_dec else None
        )
        while True:
            now_utc = datetime.now(timezone.utc)
            now_kst = now_utc.astimezone(KST)
            day = now_kst.date().isoformat()
            state, error = "waiting", None
            try:
                if (folder / "STOP").exists() or day > until.isoformat():
                    state = "stopped" if (folder / "STOP").exists() else "finished"
                else:
                    if day != loaded_day:
                        calendar = toss_api.get_market_calendar("KR", day)
                        regular_window(calendar, day)
                        loaded_day, bars, last_bar_refresh_slot = day, pd.DataFrame(), None
                    win = regular_window(calendar, day)
                    if win:
                        opening, cont_end, closing_dt = win
                        if now_utc >= closing_dt and day == until.isoformat():
                            state = "finished"
                        elif opening <= now_utc < cont_end:
                            # Wait 15s past each timeframe boundary so Toss finishes indexing the closing 1m candle.
                            effective_kst = now_kst - timedelta(seconds=15)
                            slot_idx = (effective_kst.hour * 60 + effective_kst.minute) // step
                            slot = (day, slot_idx)
                            slot_start = effective_kst.replace(
                                hour=(slot_idx * step) // 60, minute=(slot_idx * step) % 60,
                                second=0, microsecond=0,
                            )
                            expected_bar_ts = slot_start - timedelta(minutes=step)
                            allow_decide = (slot == last_bar_refresh_slot)
                            if bars.empty or slot != last_bar_refresh_slot:
                                fetch_now = datetime.now(timezone.utc)
                                raw = fetch_1m_history(symbol, pages, timeframe=timeframe, now_utc=fetch_now)
                                bars = build_completed_bars(raw, timeframe, fetch_now)
                                latest_1m_ts = bars.attrs.get("latest_1m_ts")
                                # Retry up to 120s past boundary if Toss hasn't indexed the closing 1m candle yet.
                                bar_ready = (
                                    not bars.empty
                                    and bars.index[-1] >= expected_bar_ts
                                    and latest_1m_ts is not None
                                    and latest_1m_ts >= slot_start - timedelta(minutes=1)
                                )
                                timed_out = (
                                    effective_kst >= slot_start + timedelta(seconds=120)
                                    or expected_bar_ts < opening.astimezone(KST)
                                )
                                if bar_ready or timed_out:
                                    last_bar_refresh_slot = slot
                                    allow_decide = True
                            quote = toss_api.get_price(symbol)
                            received, meta = (False, None)
                            if quote:
                                received, meta = observe(
                                    db, symbol, timeframe, quote, datetime.now(timezone.utc),
                                    opening, cont_end, bars, slippage,
                                    allow_decide=allow_decide,
                                )
                            if meta:
                                last_signal = meta
                            state = "regular" if received else "waiting_for_fresh_quote"
                        elif cont_end <= now_utc < closing_dt:
                            state = "closing_auction_wait"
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
                cash, shares, entry_krw, peak_krw = load_account(db)
                mark = db.execute("SELECT day, quote_at, price_krw, equity_krw FROM marks ORDER BY day DESC LIMIT 1").fetchone()
                save_json(folder / "status.json", {
                    "state": state, "as_of_kst": datetime.now(KST).isoformat(timespec="seconds"),
                    "pid": os.getpid(), "through_kr_date": str(until), "session": day,
                    "symbol": symbol, "timeframe": timeframe, "strategy": "Donchian(20,10)+EMA20>60+ATR3.0",
                    "slippage": slippage, "fee_rate": ETF_FEE_RATE, "currency": "KRW",
                    "cash_krw": cash, "shares": shares, "entry_krw": entry_krw, "peak_krw": peak_krw,
                    "marked_equity_krw": mark[3] if mark else SEED_KRW,
                    "last_mark": dict(zip(("day", "quote_at", "price_krw"), mark[:3])) if mark else None,
                    "last_signal": last_signal,
                    "decisions": db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0],
                    "fills": db.execute("SELECT COUNT(*) FROM decisions WHERE delta!=0").fetchone()[0],
                    "error": error,
                })
            except Exception as status_exc:
                _log_error(folder, f"STATUS_WRITE_ERROR {type(status_exc).__name__}: {status_exc}")
            if state in ("finished", "stopped"):
                return
            time.sleep(60 if state in ("waiting", "closing_auction_wait") else 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Isolated pilot directory")
    parser.add_argument("--through", type=date.fromisoformat, required=True, help="Last KRX session (YYYY-MM-DD)")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Domestic ETF code (default: 122630)")
    parser.add_argument("--timeframe", choices=tuple(VALID_TIMEFRAMES), default="30m", help="Bar size (15m|30m|60m)")
    parser.add_argument("--slippage", type=float, default=0.0005, help="One-way slippage (default: 0.0005)")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    run(args.folder, args.symbol, args.timeframe, args.through, args.slippage)
