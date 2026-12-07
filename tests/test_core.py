# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 LocalWarmEdge contributors

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from litertlm_forge.core import (
    DEFAULT_PREFILLS,
    ForgeError,
    architecture_warning,
    find_bundles,
    human_size,
    parse_prefills,
    resolve_source,
    slugify,
    validate_litertlm_header,
)


def make_container(path: Path, payload: bytes = b"x" * 64) -> None:
    header = b"LITERTLM" + struct.pack("<III", 1, 2, 3) + b"\0" * 4 + struct.pack("<Q", 32)
    path.write_bytes(header + payload)


def test_slugify_is_safe_and_stable() -> None:
    assert slugify("org/My Model v1.0") == "org-My-Model-v1.0"
    assert slugify("...") == "model"
    assert slugify("a" * 200).__len__() <= 96


def test_human_size() -> None:
    assert human_size(12) == "12 B"
    assert human_size(1536).startswith("1.5 KB")


def test_validate_litertlm_header(tmp_path: Path) -> None:
    model = tmp_path / "model.litertlm"
    make_container(model)
    header = validate_litertlm_header(model)
    assert header["magic"] == "LITERTLM"
    assert header["version"] == "1.2.3"
    assert header["headerEndOffset"] == 32
    assert header["sizeBytes"] == model.stat().st_size


def test_rejects_renamed_checkpoint(tmp_path: Path) -> None:
    model = tmp_path / "fake.litertlm"
    model.write_bytes(b"not a litertlm file" + b"\0" * 64)
    with pytest.raises(ForgeError, match="magic"):
        validate_litertlm_header(model)


def test_find_bundles_prefers_largest(tmp_path: Path) -> None:
    small = tmp_path / "small.litertlm"
    large = tmp_path / "large.litertlm"
    make_container(small)
    make_container(large, b"x" * 128)
    assert find_bundles(tmp_path)[0] == large


def test_resolve_source_local_and_hub(tmp_path: Path) -> None:
    local = tmp_path / "model"
    local.mkdir()
    (local / "config.json").write_text('{"model_type":"gemma3"}', encoding="utf-8")
    resolved = resolve_source(str(local))
    assert resolved.kind == "local"
    assert resolved.path == local.resolve()

    hub = resolve_source("google/gemma-3-270m-it@main")
    assert hub.kind == "huggingface"
    assert hub.repo_id == "google/gemma-3-270m-it"
    assert hub.revision == "main"


def test_resolve_source_rejects_garbage() -> None:
    with pytest.raises(ForgeError):
        resolve_source("not a model")


def test_prefills() -> None:
    assert parse_prefills("8, 4,2") == "8,4,2"
    with pytest.raises(ForgeError):
        parse_prefills("8,0")


def test_architecture_warnings() -> None:
    assert architecture_warning("gemma3") is None
    assert "hybrid" in (architecture_warning("lfm2") or "")
    assert "MoE" in (architecture_warning("mixtral") or "")
    assert "not on the documented" in (architecture_warning("unknown_family") or "")


def test_default_prefills_non_empty() -> None:
    assert DEFAULT_PREFILLS.startswith("1024")
