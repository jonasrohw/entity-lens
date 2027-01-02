from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from entity_lens import cli, corpus, scheduler, wikipedia

runner = CliRunner()


def test_help_lists_every_stage() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "download-data",
        "download-models",
        "evaluate-all",
        "experiments",
        "answers-all",
        "swap-dataset",
        "corpus-download",
        "corpus-scan",
        "wikipedia",
        "attribute-rates",
        "report",
        "manifest",
        "verify-artifacts",
    ):
        assert command in result.output


def test_manifest_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENTITY_LENS_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("ENTITY_LENS_DATA_DIR", str(tmp_path / "absent-data"))
    (tmp_path / "result.json").write_text("{}")
    assert runner.invoke(cli.app, ["manifest"]).exit_code == 0
    assert runner.invoke(cli.app, ["verify-artifacts"]).exit_code == 0
    (tmp_path / "result.json").write_text("[]")
    assert runner.invoke(cli.app, ["verify-artifacts"]).exit_code != 0


@pytest.fixture
def jobs(monkeypatch: pytest.MonkeyPatch) -> list[scheduler.Job]:
    captured: list[scheduler.Job] = []
    monkeypatch.setattr(scheduler, "available_devices", lambda memory: [0, 1, 2, 3])
    monkeypatch.setattr(scheduler, "run_jobs", lambda jobs, log_dir, devices: captured.extend(jobs))
    return captured


def test_evaluate_all_covers_both_datasets(jobs: list[scheduler.Job]) -> None:
    assert runner.invoke(cli.app, ["evaluate-all"]).exit_code == 0
    assert len(jobs) == 24
    assert {job.gpus for job in jobs} == {1, 2}
    assert sum("--bear" in job.command for job in jobs) == 12


def test_answers_schedule(jobs: list[scheduler.Job]) -> None:
    assert runner.invoke(cli.app, ["answers-all", "--model", "gptj"]).exit_code == 0
    assert [job.name for job in jobs] == ["answers_gptj"]


def test_experiments_schedule(jobs: list[scheduler.Job]) -> None:
    assert runner.invoke(cli.app, ["experiments"]).exit_code == 0
    names = {job.name for job in jobs}
    assert {"numeric_objects", "prompt_variants", "layer_variants", "reference_sets", "swap", "prominence_0"} <= names


def test_scheduled_commands_exist(jobs: list[scheduler.Job]) -> None:
    """Every scheduled stage has to be a command with the arguments that the scheduler passes."""
    for stage in ("evaluate-all", "answers-all", "experiments"):
        runner.invoke(cli.app, [stage])
    assert len(jobs) == 24 + 12 + 9
    for job in jobs:
        arguments = job.command[job.command.index("entity_lens") + 1 :]
        assert runner.invoke(cli.app, [*arguments, "--help"]).exit_code == 0


def test_cpu_stages_keep_saved_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The corpus stages download terabytes, so a saved result must stop them."""
    calls: list[str] = []
    for module, names in ((corpus, ("download", "scan", "facts")), (wikipedia, ("prepare", "retrieve", "score"))):
        for name in names:
            monkeypatch.setattr(module, name, lambda *args, label=name, **kwargs: calls.append(label))
    stages = ("corpus-download", "corpus-scan", "wikipedia", "attribute-rates")
    for stage in stages:
        assert runner.invoke(cli.app, [stage]).exit_code == 0
    assert not calls
    monkeypatch.setenv("ENTITY_LENS_ARTIFACTS_DIR", str(tmp_path))
    for stage in stages:
        assert runner.invoke(cli.app, [stage]).exit_code == 0
    assert set(calls) == {"download", "scan", "facts", "prepare", "retrieve", "score"}


def test_stages_call_their_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    for module, name in (
        (cli.pipeline, "evaluate_model"),
        (cli.pipeline, "evaluate_without_trailing_space"),
        (cli.answers, "generate"),
        (cli.lens_variants, "run"),
        (cli.prominence, "generate"),
        (cli.reference_sets, "run"),
        (cli.swap, "run"),
        (cli.swap_dataset, "build"),
    ):
        label = f"{module.__name__}.{name}"
        monkeypatch.setattr(module, name, lambda *args, label=label, **kwargs: calls.append(label))
    for arguments in (
        ["evaluate", "gptj"],
        ["numeric-objects"],
        ["answers", "gptj"],
        ["prompt-variants"],
        ["layer-variants"],
        ["prominence", "0"],
        ["reference-sets"],
        ["swap"],
        ["swap-dataset"],
    ):
        assert runner.invoke(cli.app, arguments).exit_code == 0
    assert len(calls) == 9
