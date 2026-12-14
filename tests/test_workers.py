"""Worker count used by the converters: --workers > OMNIMEDSEG_WORKERS > memory-based default."""

import pytest

from omnimedseg.cli.main import build_parser
from omnimedseg.core import workers


def test_default_is_limited_by_memory_and_cores(monkeypatch):
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(workers, "_total_memory_gb", lambda: 15.5)
    assert workers.worker_count() == 3
    monkeypatch.setattr(workers, "_total_memory_gb", lambda: 512)
    assert workers.worker_count() == 16
    monkeypatch.setattr(workers, "_total_memory_gb", lambda: 2)
    assert workers.worker_count() == 1


def test_precedence(monkeypatch):
    monkeypatch.setenv(workers.ENV_VAR, "5")
    assert workers.worker_count() == 5
    workers.set_workers(2)
    assert workers.worker_count() == 2
    workers.set_workers(None)
    assert workers.worker_count() == 5


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_invalid_env_value(monkeypatch, value):
    monkeypatch.setenv(workers.ENV_VAR, value)
    with pytest.raises(ValueError):
        workers.worker_count()


def test_cli_option(monkeypatch):
    from omnimedseg.cli import commands

    seen = {}
    monkeypatch.setattr(commands, "run_pipeline", lambda cards, **kw: seen.setdefault("n", workers.worker_count()) and 0)
    args = build_parser().parse_args(["prepare", "HRF", "-j", "2"])
    args.func(args)
    assert seen["n"] == 2


@pytest.mark.parametrize("value", ["0", "x"])
def test_cli_rejects_bad_values(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["convert", "HRF", "--workers", value])
