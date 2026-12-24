#!/usr/bin/env python3
"""Run the whole suite as independent shards at the same time.

Each shard is one ordinary ``pytest --shard I/N`` process that imports only its
own files, so N shards need far less memory than ``pytest -n N``, where every
worker imports the whole suite. Together the shards run every test once.

Examples:
    tests/run_parallel.py
    tests/run_parallel.py --jobs 6
    tests/run_parallel.py --isolated -- -m "not slow"

Only a summary is printed. Full output stays in the log directory it names.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# A shard peaks well below this, but some start app servers and browsers.
MEMORY_PER_JOB = 2 * 1024**3
MAX_DEFAULT_JOBS = 12
# pytest's exit code when nothing was collected, e.g. a narrow -k or -m.
NO_TESTS_COLLECTED = 5

_COUNTS = re.compile(r"(\d+) (failed|passed|skipped|xfailed|xpassed|errors?)\b")


def default_jobs() -> int:
    """Physical cores, lowered when free memory could not hold that many."""
    try:
        import psutil
    except ImportError:
        return max(1, min(MAX_DEFAULT_JOBS, (os.cpu_count() or 2) // 2))
    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    by_memory = psutil.virtual_memory().available // MEMORY_PER_JOB
    return int(max(1, min(MAX_DEFAULT_JOBS, cores, by_memory)))


def shard_command(index: int, count: int, isolated: bool, pytest_args: list[str]) -> list[str]:
    """Build the pytest command for one shard."""
    wrapper = [str(PROJECT_ROOT / "scripts" / "test-isolated")] if isolated else []
    return [
        *wrapper, sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--shard", f"{index}/{count}", *pytest_args,
    ]


def summarize(log: str) -> tuple[dict[str, int], list[str]]:
    """Return the outcome counts and the failed test lines of one shard log."""
    lines = log.splitlines()
    counts: dict[str, int] = {}
    for number, outcome in _COUNTS.findall(lines[-1] if lines else ""):
        counts["error" if outcome == "errors" else outcome] = int(number)
    return counts, [line for line in lines if line.startswith(("FAILED ", "ERROR tests/"))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", "-j", type=int, default=None, help="shards to run at once (default: by cores and memory)")
    parser.add_argument("--isolated", action="store_true", help="run each shard through scripts/test-isolated")
    parser.add_argument("pytest_args", nargs="*", help="extra pytest arguments, after --")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if os.environ.get("APP_PORT"):
        parser.error("APP_PORT selects live smoke tests, which need one process: use pytest -n 0")

    count = args.jobs or default_jobs()
    logs = Path(tempfile.mkdtemp(prefix="odysseus-tests-"))
    print(f"Running {count} shards. Logs: {logs}", flush=True)
    started = time.monotonic()
    running: dict[int, subprocess.Popen] = {}
    failed_shards: list[int] = []
    totals: dict[str, int] = {}
    failures: list[str] = []
    try:
        for index in range(1, count + 1):
            with open(logs / f"{index}.log", "wb") as log:
                running[index] = subprocess.Popen(
                    shard_command(index, count, args.isolated, args.pytest_args),
                    cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                )
        while running:
            for index, process in list(running.items()):
                if process.poll() is None:
                    continue
                del running[index]
                text = (logs / f"{index}.log").read_text(encoding="utf-8", errors="replace")
                counts, failed = summarize(text)
                for outcome, number in counts.items():
                    totals[outcome] = totals.get(outcome, 0) + number
                failures += failed
                if process.returncode not in (0, NO_TESTS_COLLECTED):
                    failed_shards.append(index)
                print(f"shard {index}/{count}: exit {process.returncode} after {time.monotonic() - started:.0f}s", flush=True)
            time.sleep(0.1)
    finally:
        for process in running.values():
            process.terminate()
        for process in running.values():
            process.wait()

    for line in sorted(failures):
        print(line)
    print(", ".join(f"{number} {outcome}" for outcome, number in sorted(totals.items())) or "no tests ran")
    if not failed_shards and not totals.get("passed"):
        return NO_TESTS_COLLECTED
    return 1 if failed_shards else 0


if __name__ == "__main__":
    raise SystemExit(main())
