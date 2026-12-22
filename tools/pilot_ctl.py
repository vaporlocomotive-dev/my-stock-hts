"""Inspect, start/resume, and stop the isolated paper-trading pilots."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

PILOTS = {
    "us": {
        "label": "US TQQQ DCA+Combo(60/20+QQQ200SMA)",
        "script": "tools/us_paper_pilot.py",
        "prefix_args": ["forward"],
        "folder": "data/tqqq-dca-combo-20261202",
        "db": "usd-dca-paper.sqlite",
        "equity_key": "marked_equity_usd",
        "through_key": "through_us_date",
    },
    "kr": {
        "label": "KR 122630 Intraday 30m Donchian+EMA",
        "script": "tools/kr_intraday_pilot.py",
        "prefix_args": [],
        "folder": "data/kodex122630-intraday-30m-20261202",
        "db": "kr-intraday-paper.sqlite",
        "equity_key": "marked_equity_krw",
        "through_key": "through_kr_date",
    },
}


def _pid_alive_os(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        ERROR_ACCESS_DENIED = 5
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pid_cmdline(pid: int) -> str | None:
    if not _pid_alive_os(pid):
        return None
    if os.name == "nt":
        try:
            r = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter \"ProcessId = {int(pid)}\").CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return None
    proc_cmd = Path(f"/proc/{int(pid)}/cmdline")
    try:
        if proc_cmd.exists():
            return proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    try:
        r = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return ""


def _is_lock_held(folder: Path) -> bool:
    lock_path = folder / "runner.lock.sqlite"
    if not lock_path.exists():
        return False
    try:
        with closing(sqlite3.connect(lock_path, timeout=0, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            return False
    except sqlite3.OperationalError as exc:
        return "locked" in str(exc).lower()
    except sqlite3.Error:
        return False


def is_pilot_running(pid, expected_script: str) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    cmd = _pid_cmdline(pid_int)
    if cmd is None:
        return False
    norm_cmd = cmd.replace("\\", "/")
    norm_script = expected_script.replace("\\", "/")
    return norm_script in norm_cmd or Path(expected_script).name in norm_cmd


def _inspect_sqlite(db_path: Path) -> str | None:
    if not db_path.exists():
        return None
    try:
        with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)) as conn:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            return str(row[0]) if row else "unknown"
    except sqlite3.Error as exc:
        return f"error:{exc}"


def _age_seconds(as_of: str | None) -> float | None:
    if not as_of:
        return None
    try:
        dt = datetime.fromisoformat(str(as_of))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round((datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds(), 1)
    except ValueError:
        return None


def read_pilot_status(name: str, base_dir: Path = ROOT) -> dict:
    cfg = PILOTS[name]
    folder = base_dir / cfg["folder"]
    status_path = folder / "status.json"
    status = {}
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            status = {"error": f"status_read_error: {exc}"}
    pid = status.get("pid")
    lock_held = _is_lock_held(folder)
    pid_ok = False
    try:
        pid_ok = bool(pid) and _pid_alive_os(int(pid))
    except (TypeError, ValueError):
        pid_ok = False
    alive = (is_pilot_running(pid, cfg["script"]) if pid else False) or (lock_held and (pid_ok or not pid))
    as_of = status.get("as_of") or status.get("as_of_kst")
    age = _age_seconds(as_of)
    return {
        "name": name,
        "label": cfg["label"],
        "folder": str(folder),
        "alive": alive,
        "lock_held": lock_held,
        "pid": pid,
        "state": status.get("state"),
        "as_of": as_of,
        "age_seconds": age,
        "stale": (age is not None and age > 180),
        "session": status.get("session"),
        "through": status.get(cfg["through_key"]),
        "equity": status.get(cfg["equity_key"]),
        "decisions": status.get("decisions"),
        "fills": status.get("fills"),
        "sqlite_integrity": _inspect_sqlite(folder / cfg["db"]),
        "stop_file": (folder / "STOP").exists(),
        "error": status.get("error"),
    }


def pilot_command(name: str, through: str, python_exe: str = sys.executable, base_dir: Path = ROOT) -> list[str]:
    cfg = PILOTS[name]
    script = str(base_dir / cfg["script"])
    folder = str(base_dir / cfg["folder"])
    return [python_exe, script, *cfg["prefix_args"], "--folder", folder, "--through", through]


def _spawn_windows_wmi(cmd: list[str], cwd: Path) -> int:
    """Spawn via WMI Win32_Process.Create so the pilot survives parent job/terminal teardown."""
    cmdline = subprocess.list2cmdline(cmd)
    escaped_cmd = cmdline.replace("'", "''")
    escaped_cwd = str(cwd).replace("'", "''")
    ps_script = (
        "$ErrorActionPreference='Stop';"
        "$si = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ShowWindow=[uint16]0} -ClientOnly;"
        f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{CommandLine='{escaped_cmd}';CurrentDirectory='{escaped_cwd}';ProcessStartupInformation=$si}};"
        "if ($r.ReturnValue -ne 0) { throw \"Win32_Process.Create failed: $($r.ReturnValue)\" };"
        "Write-Output $r.ProcessId"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode != 0:
        raise OSError(res.stderr.strip() or res.stdout.strip() or "WMI spawn failed")
    return int(res.stdout.strip().splitlines()[-1])


def ensure_pilots(
    names,
    through: str,
    python_exe: str = sys.executable,
    base_dir: Path = ROOT,
    spawn_fn=None,
    restart: bool = False,
) -> list[dict]:
    date.fromisoformat(through)
    results = []
    for name in names:
        cur = read_pilot_status(name, base_dir=base_dir)
        folder = Path(cur["folder"])
        if cur["alive"]:
            if not restart:
                if cur.get("through") and cur.get("through") != through:
                    results.append({
                        "name": name,
                        "action": "through_mismatch",
                        "pid": cur["pid"],
                        "current_through": cur.get("through"),
                        "requested_through": through,
                    })
                else:
                    results.append({"name": name, "action": "already_running", "pid": cur["pid"]})
                continue
            stop_res = stop_pilots([name], base_dir=base_dir, wait=True)
            if stop_res and stop_res[0].get("action") == "stop_timeout":
                results.append({"name": name, "action": "stop_timeout", "pid": cur["pid"]})
                continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "STOP").unlink(missing_ok=True)
        cmd = pilot_command(name, through, python_exe=python_exe, base_dir=base_dir)
        if spawn_fn is not None:
            pid = spawn_fn(cmd, folder, base_dir)
        elif os.name == "nt":
            pid = _spawn_windows_wmi(cmd, base_dir)
        else:
            log_path = folder / "pilot.log"
            with open(log_path, "a", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(base_dir),
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
                pid = proc.pid
        action = "started"
        if spawn_fn is None:
            time.sleep(1.0)
            if not _pid_alive_os(pid):
                action = "spawn_failed"
        results.append({"name": name, "action": action, "pid": pid, "through": through})
    return results


def stop_pilots(names, base_dir: Path = ROOT, wait: bool = False, timeout: float = 90.0) -> list[dict]:
    results = []
    for name in names:
        folder = base_dir / PILOTS[name]["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        stop_path = folder / "STOP"
        stop_path.write_text("stop\n", encoding="ascii")
        action = "stop_requested"
        if wait:
            deadline = time.monotonic() + float(timeout)
            while True:
                cur = read_pilot_status(name, base_dir=base_dir)
                if not cur["alive"] and not _is_lock_held(folder):
                    action = "stopped"
                    break
                if time.monotonic() >= deadline:
                    action = "stop_timeout"
                    break
                time.sleep(1.0)
        results.append({"name": name, "action": action, "stop_file": str(stop_path)})
    return results


def _resolve_targets(target: str) -> list[str]:
    return ["us", "kr"] if target == "all" else [target]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "ensure", "stop"))
    parser.add_argument("--target", choices=("all", "us", "kr"), default="all")
    parser.add_argument("--through", default="2026-12-31", help="End session date YYYY-MM-DD (for ensure)")
    parser.add_argument("--restart", action="store_true", help="Stop and restart running pilots (for ensure)")
    parser.add_argument("--wait", action="store_true", help="Wait until pilots exit and release lock (for stop)")
    args = parser.parse_args(argv)
    targets = _resolve_targets(args.target)
    if args.action == "status":
        out = [read_pilot_status(n) for n in targets]
    elif args.action == "ensure":
        try:
            date.fromisoformat(args.through)
        except ValueError as exc:
            parser.error(f"invalid --through date: {exc}")
        out = ensure_pilots(targets, through=args.through, restart=args.restart)
    else:
        out = stop_pilots(targets, wait=args.wait)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
