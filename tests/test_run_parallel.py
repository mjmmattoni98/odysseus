"""Tests for the parallel shard runner in tests/run_parallel.py."""
from __future__ import annotations

import sys

import pytest

from tests import run_parallel


def _fake_shards(monkeypatch, scripts):
    """Replace pytest with one short Python program per shard."""
    monkeypatch.delenv("APP_PORT", raising=False)
    monkeypatch.setattr(
        run_parallel, "shard_command",
        lambda index, count, isolated, pytest_args: [sys.executable, "-c", scripts[index - 1]],
    )


def test_every_shard_runs_and_forwards_pytest_arguments():
    commands = [run_parallel.shard_command(i, 3, False, ["-k", "notes"]) for i in (1, 2, 3)]
    assert [c[c.index("--shard") + 1] for c in commands] == ["1/3", "2/3", "3/3"]
    assert all(c[-2:] == ["-k", "notes"] for c in commands)
    assert run_parallel.shard_command(1, 3, True, [])[0].endswith("scripts/test-isolated")


def test_summary_reads_counts_and_failures():
    counts, failed = run_parallel.summarize(
        "ERROR    app:log.py captured log line\nFAILED tests/test_a.py::test_x - boom\n"
        "1 failed, 20 passed, 3 skipped, 2 errors in 4.10s"
    )
    assert counts == {"failed": 1, "passed": 20, "skipped": 3, "error": 2}
    assert failed == ["FAILED tests/test_a.py::test_x - boom"]


def test_one_failing_shard_fails_the_run_and_is_reported(monkeypatch, capsys):
    _fake_shards(monkeypatch, [
        "print('4 passed in 0.1s')",
        "print('FAILED tests/test_a.py::test_x - boom\\n1 failed, 2 passed in 0.1s'); raise SystemExit(1)",
    ])
    assert run_parallel.main(["--jobs", "2"]) == 1
    output = capsys.readouterr().out
    assert "FAILED tests/test_a.py::test_x" in output
    assert "1 failed, 6 passed" in output


def test_a_crashed_shard_fails_the_run_without_a_summary_line(monkeypatch):
    _fake_shards(monkeypatch, ["print('4 passed in 0.1s')", "import os; os._exit(3)"])
    assert run_parallel.main(["--jobs", "2"]) == 1


def test_empty_shards_are_fine_unless_all_are_empty(monkeypatch):
    empty = "print('no tests ran in 0.1s'); raise SystemExit(5)"
    _fake_shards(monkeypatch, ["print('4 passed in 0.1s')", empty])
    assert run_parallel.main(["--jobs", "2"]) == 0
    _fake_shards(monkeypatch, [empty, empty])
    assert run_parallel.main(["--jobs", "2"]) == 5


def test_live_smoke_runs_are_refused(monkeypatch):
    monkeypatch.setenv("APP_PORT", "7000")
    with pytest.raises(SystemExit):
        run_parallel.main(["--jobs", "2"])
