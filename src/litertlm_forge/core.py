# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 LocalWarmEdge contributors

"""Core helpers shared by the LiteRT-LM Forge CLI commands."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

MAGIC = b"LITERTLM"
DEFAULT_PREFILLS = "1024,512,256,128,64,32,16,8,4,2,1"
DEFAULT_QUANTIZATION = "dynamic_wi8_afp32"
DEFAULT_PROMPTS = (
    "Reply with exactly: LOCALWARMEDGE_OK",
    "What is 17 + 25? Answer briefly.",
    "Write one short sentence about running AI on a phone.",
)

# Architectures that the official HF export path currently documents as tested.
# This is a warning list, not a hard gate: the converter is the source of truth.
KNOWN_DENSE_ARCHITECTURES = {
    "gemma3",
    "gemma3n",
    "gemma4",
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "smollm3",
}

# Extra families that may work through the hybrid/state-aware path. They are
# intentionally surfaced as "experimental" rather than silently accepted.
KNOWN_HYBRID_ARCHITECTURES = {
    "lfm2",
    "lfm3",
    "granite",
    "zamba2",
    "nemotron_h",
}

HIGH_RISK_ARCHITECTURES = {
    "mixtral",
    "qwen3_moe",
    "deepseek_v2",
    "deepseek_v3",
    "glm4_moe",
}


class ForgeError(RuntimeError):
    """A user-facing failure with an actionable message."""


@dataclass(frozen=True)
class SourceSpec:
    raw: str
    kind: str  # "local" or "huggingface"
    path: Path | None
    repo_id: str | None
    revision: str | None

    @property
    def display_name(self) -> str:
        if self.kind == "local" and self.path is not None:
            return self.path.name
        return (self.repo_id or self.raw).split("/")[-1]


@dataclass
class Toolchain:
    litert_torch: str | None = None
    litert_lm: str | None = None
    litert_lm_peek: str | None = None
    python: str | None = None
    toolchain_dir: Path | None = None

    @classmethod
    def detect(cls, toolchain_dir: Path | None = None) -> "Toolchain":
        return cls(
            litert_torch=find_executable("litert-torch", toolchain_dir),
            litert_lm=find_executable("litert-lm", toolchain_dir),
            litert_lm_peek=find_executable("litert-lm-peek", toolchain_dir),
            python=toolchain_python(toolchain_dir),
            toolchain_dir=toolchain_dir,
        )

    def has_peek(self) -> bool:
        if self.litert_lm_peek:
            return True
        if not self.python:
            return False
        try:
            completed = subprocess.run(
                [self.python, "-c", "import litert_lm_builder"],
                capture_output=True,
                timeout=8,
                check=False,
            )
            return completed.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def missing_tools(self) -> list[str]:
        missing: list[str] = []
        if not self.litert_torch:
            missing.append("litert-torch")
        if not self.litert_lm:
            missing.append("litert-lm")
        if not self.has_peek():
            missing.append("litert-lm-peek")
        return missing

    def require_convert(self) -> None:
        if not self.litert_torch:
            raise ForgeError(
                "litert-torch is not installed or not on PATH. "
                "Run `litertlm-forge doctor`, install the toolchain, or use the Docker image."
            )

    def require_run(self) -> None:
        if not self.litert_lm:
            raise ForgeError(
                "litert-lm is not installed or not on PATH. "
                "Run `litertlm-forge doctor`, install the toolchain, or use the Docker image."
            )

    def peek_command(self, model: Path, unpack_dir: Path | None = None) -> list[str]:
        if self.litert_lm_peek:
            command = [self.litert_lm_peek, "--litertlm_file", str(model)]
        elif self.python:
            command = [
                self.python,
                "-m",
                "litert_lm_builder.litertlm_peek_main",
                "--litertlm_file",
                str(model),
            ]
        else:
            raise ForgeError(
                "litert-lm-peek is not installed. Install litert-lm-builder or use Docker."
            )
        if unpack_dir is not None:
            command.extend(["--dump_files_dir", str(unpack_dir)])
        return command

    def run_command(self, model: Path, prompt: str) -> list[str]:
        if not self.litert_lm:
            raise ForgeError("litert-lm is not installed.")
        return [
            self.litert_lm,
            "run",
            str(model),
            "--backend",
            "cpu",
            "--max-num-tokens",
            "2048",
            "--prompt",
            prompt,
        ]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def slugify(value: str) -> str:
    """Make a safe, stable output name from a repo id, path or title."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return (cleaned or "model")[:96]


def human_size(num_bytes: int | float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_bundles(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    bundles = [
        path
        for path in directory.rglob("*.litertlm")
        if path.is_file() and path.stat().st_size > 0
    ]
    return sorted(bundles, key=lambda path: path.stat().st_size, reverse=True)


def validate_litertlm_header(path: Path) -> dict[str, object]:
    """Read the documented LiteRT-LM preamble without loading the model."""
    size = path.stat().st_size
    if size < 32:
        raise ForgeError(f"{path} is too small to be a .litertlm bundle.")
    with path.open("rb") as handle:
        preamble = handle.read(32)
    if preamble[:8] != MAGIC:
        raise ForgeError(
            f"{path} does not start with the LITERTLM magic. "
            "A renamed checkpoint is not a valid bundle."
        )
    major, minor, patch = struct.unpack_from("<III", preamble, 8)
    header_end = struct.unpack_from("<Q", preamble, 24)[0]
    if header_end < 32 or header_end > size:
        raise ForgeError(
            f"{path} has an invalid header offset ({header_end}); the file may be truncated."
        )
    return {
        "magic": MAGIC.decode("ascii"),
        "version": f"{major}.{minor}.{patch}",
        "major": major,
        "minor": minor,
        "patch": patch,
        "headerEndOffset": header_end,
        "sizeBytes": size,
    }


def resolve_source(raw: str, revision: str | None = None) -> SourceSpec:
    """Resolve a local directory or `org/model[@revision]` reference."""
    candidate = Path(raw).expanduser()
    if candidate.exists():
        if not candidate.is_dir():
            raise ForgeError(f"{candidate} is not a directory.")
        return SourceSpec(
            raw=raw,
            kind="local",
            path=candidate.resolve(),
            repo_id=None,
            revision=None,
        )

    source = raw.strip()
    if "@" in source:
        source, embedded_revision = source.split("@", 1)
        revision = revision or embedded_revision
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", source):
        raise ForgeError(
            f"`{raw}` is neither an existing directory nor a Hugging Face repo id "
            "like `google/gemma-3-270m-it`."
        )
    return SourceSpec(
        raw=raw,
        kind="huggingface",
        path=None,
        repo_id=source,
        revision=revision,
    )


def read_local_config(model_dir: Path) -> dict[str, object]:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise ForgeError(
            f"{model_dir} has no config.json. Point at a Hugging Face model directory "
            "with config.json and safetensors weights."
        )
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ForgeError(f"Could not read {config_path}: {error}") from error
    return data if isinstance(data, dict) else {}


def _lazy_huggingface_hub():
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        return None, None
    return HfApi, hf_hub_download


def collect_source_metadata(
    source: SourceSpec,
    *,
    token: str | None = None,
    offline: bool = False,
) -> dict[str, object]:
    """Best-effort model type, license and revision. Never blocks conversion."""
    metadata: dict[str, object] = {
        "kind": source.kind,
        "raw": source.raw,
    }
    if source.kind == "local" and source.path is not None:
        config = read_local_config(source.path)
        metadata["modelType"] = config.get("model_type")
        metadata["revision"] = "local"
        metadata["repoId"] = None
        return metadata

    metadata["repoId"] = source.repo_id
    metadata["revision"] = source.revision or "main"
    if offline:
        return metadata

    HfApi, hf_hub_download = _lazy_huggingface_hub()
    if HfApi is None:
        return metadata

    try:
        info = HfApi().model_info(
            repo_id=source.repo_id,
            revision=source.revision,
            token=token,
        )
        metadata["revision"] = getattr(info, "sha", None) or metadata["revision"]
        card = getattr(info, "cardData", None)
        if isinstance(card, dict) and card.get("license"):
            metadata["license"] = card["license"]
        metadata["gated"] = bool(getattr(info, "gated", False))
    except Exception as error:  # Network/private model: keep going.
        metadata["metadataWarning"] = f"{type(error).__name__}: {error}"

    try:
        config_path = hf_hub_download(
            repo_id=source.repo_id,
            filename="config.json",
            revision=source.revision,
            token=token,
        )
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if isinstance(config, dict):
            metadata["modelType"] = config.get("model_type")
    except Exception:
        # The converter will download the full checkpoint and report a useful error.
        pass
    return metadata


def architecture_warning(model_type: object) -> str | None:
    if not isinstance(model_type, str) or not model_type:
        return "Architecture was not detected; the converter will decide whether it is supported."
    normalized = model_type.lower()
    if normalized in KNOWN_DENSE_ARCHITECTURES:
        return None
    if normalized in KNOWN_HYBRID_ARCHITECTURES:
        return (
            f"`{model_type}` is a hybrid/stateful family. It may need a state-aware export "
            "and executor metadata; test the generated bundle carefully."
        )
    if normalized in HIGH_RISK_ARCHITECTURES:
        return (
            f"`{model_type}` is a MoE/MLA architecture that is currently high-risk or "
            "unsupported by the standard export path."
        )
    return (
        f"`{model_type}` is not on the documented tested list. The converter may still work; "
        "inspect and smoke-test the result."
    )


def parse_prefills(raw: str) -> str:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise ForgeError("--prefill-lengths must contain at least one integer.")
    parsed: list[int] = []
    for value in values:
        try:
            number = int(value)
        except ValueError as error:
            raise ForgeError(f"Invalid prefill length: {value}") from error
        if number <= 0:
            raise ForgeError(f"Prefill lengths must be positive: {value}")
        parsed.append(number)
    return ",".join(str(value) for value in parsed)


def shell_join(command: Sequence[str]) -> str:
    try:
        return shlex.join(command)
    except AttributeError:  # pragma: no cover - Python < 3.8 only
        return " ".join(shlex.quote(part) for part in command)


def run_streaming(
    command: Sequence[str],
    *,
    log_path: Path,
    console,
    timeout: int,
    env: dict[str, str] | None = None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold cyan]$[/] {shell_join(command)}", markup=True)
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    process_env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {shell_join(command)}\n\n")
        log.flush()
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=process_env,
        )
        timed_out = {"value": False}

        def kill_process() -> None:
            timed_out["value"] = True
            try:
                process.kill()
            except OSError:
                pass

        timer = threading.Timer(timeout, kill_process) if timeout > 0 else None
        if timer:
            timer.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                console.print(line.rstrip(), markup=False, highlight=False)
            return_code = process.wait()
        finally:
            if timer:
                timer.cancel()
        if timed_out["value"]:
            raise ForgeError(f"Command timed out after {timeout}s. See {log_path}.")
        if return_code != 0:
            raise ForgeError(
                f"Command failed with exit code {return_code}. See {log_path}."
            )
        return return_code


@dataclass
class Captured:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    log_path: Path


def run_capture(
    command: Sequence[str],
    *,
    log_path: Path,
    timeout: int = 600,
    env: dict[str, str] | None = None,
) -> Captured:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    process_env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=process_env,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = (error.stderr or "") + f"\nTimed out after {timeout}s."
        log_path.write_text(stdout + "\n" + stderr, encoding="utf-8")
        raise ForgeError(f"Command timed out. See {log_path}.") from error
    log_path.write_text(
        f"$ {shell_join(command)}\n\n{completed.stdout}\n{completed.stderr}",
        encoding="utf-8",
    )
    return Captured(
        command=list(command),
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        log_path=log_path,
    )


def find_executable(name: str, toolchain_dir: Path | None = None) -> str | None:
    if toolchain_dir is not None:
        candidates = [
            toolchain_dir / "bin" / name,
            toolchain_dir / "Scripts" / f"{name}.exe",
            toolchain_dir / "Scripts" / name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        for suffix in (".exe", ".bat", ".cmd"):
            found = shutil.which(name + suffix)
            if found:
                return found
    return None


def toolchain_python(toolchain_dir: Path | None = None) -> str | None:
    if toolchain_dir is not None:
        candidates = [
            toolchain_dir / "bin" / "python",
            toolchain_dir / "bin" / "python3",
            toolchain_dir / "Scripts" / "python.exe",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return sys.executable or None


def tool_version(command: str | None, timeout: int = 8) -> str | None:
    if not command:
        return None
    for flag in ("--version", "-V"):
        try:
            completed = subprocess.run(
                [command, flag],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = (completed.stdout or completed.stderr or "").strip().splitlines()
        if text:
            return text[0].strip()
    return None


def total_ram_gb() -> float | None:
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass
    if os.name != "nt":
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 1)
        except (ValueError, OSError, AttributeError):
            return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / (1024**3), 1)
    except Exception:
        return None


def disk_free_gb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / (1024**3), 1)
    except OSError:
        return None


def system_summary() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpuCount": os.cpu_count(),
        "ramGb": total_ram_gb(),
        "diskFreeGb": disk_free_gb(Path.cwd()),
    }


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_manifest(
    *,
    name: str,
    source: SourceSpec,
    metadata: dict[str, object],
    bundle: Path,
    quantization: str,
    cache_length: int,
    prefill_lengths: str,
    extra_bundles: Iterable[Path],
    smoke_results: Sequence[dict[str, object]],
    toolchain: Toolchain,
    command: Sequence[str],
    output_dir: Path,
) -> dict[str, object]:
    return {
        "format": "localwarmedge-model/1",
        "name": name,
        "createdAt": utc_now(),
        "source": {
            "input": source.raw,
            "kind": source.kind,
            "repoId": metadata.get("repoId"),
            "revision": metadata.get("revision"),
            "modelType": metadata.get("modelType"),
            "license": metadata.get("license"),
            "gated": metadata.get("gated"),
        },
        "file": {
            "name": bundle.name,
            "path": str(bundle),
            "sha256": sha256_file(bundle),
            "sizeBytes": bundle.stat().st_size,
            "size": human_size(bundle.stat().st_size),
        },
        "runtime": {
            "quantization": quantization,
            "cacheLength": cache_length,
            "prefillLengths": prefill_lengths,
        },
        "toolchain": {
            "litertTorch": tool_version(toolchain.litert_torch),
            "litertLm": tool_version(toolchain.litert_lm),
            "litertLmPeek": tool_version(toolchain.litert_lm_peek),
        },
        "artifacts": {
            "outputDir": str(output_dir),
            "additionalBundles": [str(path) for path in extra_bundles],
        },
        "smokeTest": list(smoke_results),
        "command": list(command),
        "host": system_summary(),
    }
