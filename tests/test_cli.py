# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 LocalWarmEdge contributors

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from litertlm_forge.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "litertlm-forge" in result.stdout


def test_help() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "convert" in result.stdout
    assert "inspect" in result.stdout


def test_convert_dry_run(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gemma3"}', encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(model),
            "-o",
            str(tmp_path / "out"),
            "--dry-run",
            "--no-smoke-test",
        ],
    )
    assert result.exit_code == 0
    assert "litert-torch export_hf" in result.stdout
    assert not (tmp_path / "out").exists()
