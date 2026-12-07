# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 LocalWarmEdge contributors

"""Command-line interface for LiteRT-LM Forge."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .core import (
    DEFAULT_PREFILLS,
    DEFAULT_PROMPTS,
    DEFAULT_QUANTIZATION,
    ForgeError,
    SourceSpec,
    Toolchain,
    architecture_warning,
    build_manifest,
    collect_source_metadata,
    find_bundles,
    human_size,
    parse_prefills,
    resolve_source,
    run_capture,
    run_streaming,
    shell_join,
    system_summary,
    tool_version,
    validate_litertlm_header,
    write_manifest,
)

app = typer.Typer(
    name="litertlm-forge",
    help=(
        "Build LiteRT-LM .litertlm bundles from Hugging Face or local PyTorch models. "
        "The heavy conversion work runs on Linux, macOS, WSL2 or Docker."
    ),
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

DEFAULT_TOOLCHAIN_HELP = (
    "Path to a virtualenv containing litert-torch, litert-lm-builder and litert-lm. "
    "Omit it to use the current PATH."
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"litertlm-forge {__version__}")
        raise typer.Exit()


@app.callback()
def callback(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the CLI version and exit.",
    ),
) -> None:
    """LiteRT-LM Forge."""


def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _console(json_output: bool) -> Console:
    # In JSON mode, keep logs off stdout so scripts can parse the final object.
    return Console(stderr=json_output)


def _print_error(message: str, json_output: bool) -> None:
    if json_output:
        typer.echo(json.dumps({"ok": False, "error": message}, indent=2))
    Console(stderr=True).print(f"[bold red]Error:[/] {message}")


@app.command()
def doctor(
    toolchain: Optional[Path] = typer.Option(
        None,
        "--toolchain",
        help=DEFAULT_TOOLCHAIN_HELP,
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Check the host and the conversion toolchain."""
    console = _console(json_output)
    tc = Toolchain.detect(toolchain)
    peek_path = tc.litert_lm_peek
    if peek_path is None and tc.python and tc.has_peek():
        peek_path = f"{tc.python} -m litert_lm_builder.litertlm_peek_main"
    tools = [
        ("litert-torch", tc.litert_torch, tool_version(tc.litert_torch)),
        ("litert-lm", tc.litert_lm, tool_version(tc.litert_lm)),
        ("litert-lm-peek", peek_path, tool_version(tc.litert_lm_peek)),
    ]
    summary = system_summary()
    ram = summary.get("ramGb")
    disk = summary.get("diskFreeGb")
    token = bool(_hf_token())

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "ok": not tc.missing_tools(),
                    "version": __version__,
                    "host": summary,
                    "tools": [
                        {"name": name, "path": path, "version": version}
                        for name, path, version in tools
                    ],
                    "missing": tc.missing_tools(),
                    "hfTokenPresent": token,
                },
                indent=2,
            )
        )
    else:
        console.print(
            Panel.fit(
                "[bold]LiteRT-LM Forge doctor[/]\n"
                "Checks the host and the external conversion toolchain.",
                border_style="cyan",
            )
        )
        table = Table(title="Host", show_header=True, header_style="bold cyan")
        table.add_column("Property")
        table.add_column("Value")
        table.add_row("Platform", str(summary["platform"]))
        table.add_row("Python", str(summary["python"]))
        table.add_row("CPU cores", str(summary["cpuCount"]))
        table.add_row("RAM", f"{ram} GB" if ram else "unknown")
        table.add_row("Free disk", f"{disk} GB" if disk else "unknown")
        table.add_row("HF token", "present" if token else "not set")
        console.print(table)

        tools_table = Table(
            title="Conversion tools",
            show_header=True,
            header_style="bold cyan",
        )
        tools_table.add_column("Tool")
        tools_table.add_column("Status")
        tools_table.add_column("Version")
        for name, path, version in tools:
            status = "[green]ready[/]" if path else "[red]missing[/]"
            tools_table.add_row(name, status, version or "-")
        console.print(tools_table)

    if tc.missing_tools():
        console.print(
            "[yellow]Install the toolchain from requirements-toolchain.txt, "
            "or use the Docker image. See README.md.[/]"
        )
        raise typer.Exit(1)


@app.command("inspect")
def inspect_cmd(
    model: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a .litertlm bundle.",
    ),
    unpack: Optional[Path] = typer.Option(
        None,
        "--unpack",
        help="Extract the container sections and model.toml into this directory.",
    ),
    toolchain: Optional[Path] = typer.Option(
        None,
        "--toolchain",
        help=DEFAULT_TOOLCHAIN_HELP,
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Validate the container header and inspect its sections with litert-lm-peek."""
    console = _console(json_output)
    try:
        header = validate_litertlm_header(model)
    except ForgeError as error:
        _print_error(str(error), json_output)
        raise typer.Exit(1)

    tc = Toolchain.detect(toolchain)
    try:
        command = tc.peek_command(model, unpack)
    except ForgeError as error:
        _print_error(str(error), json_output)
        raise typer.Exit(1)

    if unpack is not None:
        unpack.mkdir(parents=True, exist_ok=True)
    log_path = model.parent / "peek.txt"
    captured = run_capture(command, log_path=log_path, timeout=300)

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "ok": captured.returncode == 0,
                    "header": header,
                    "peek": captured.stdout,
                    "stderr": captured.stderr,
                    "log": str(log_path),
                },
                indent=2,
            )
        )
    else:
        table = Table(title="LiteRT-LM container", header_style="bold cyan")
        table.add_column("Property")
        table.add_column("Value")
        for key in ("magic", "version", "headerEndOffset", "sizeBytes"):
            value = header[key]
            if key == "sizeBytes":
                value = f"{value} ({human_size(int(value))})"
            table.add_row(key, str(value))
        console.print(table)
        console.print(captured.stdout)
        if captured.stderr.strip():
            console.print(captured.stderr, markup=False)
        console.print(f"[dim]Saved peek output to {log_path}[/]")

    if captured.returncode != 0:
        raise typer.Exit(1)


@app.command("run")
def run_cmd(
    model: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a .litertlm bundle.",
    ),
    prompt: List[str] = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Prompt to run. Repeat for multiple prompts.",
    ),
    toolchain: Optional[Path] = typer.Option(
        None,
        "--toolchain",
        help=DEFAULT_TOOLCHAIN_HELP,
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Load a bundle and run one or more prompts through litert-lm."""
    console = _console(json_output)
    tc = Toolchain.detect(toolchain)
    try:
        tc.require_run()
        validate_litertlm_header(model)
    except ForgeError as error:
        _print_error(str(error), json_output)
        raise typer.Exit(1)

    prompts = prompt or list(DEFAULT_PROMPTS)
    results: list[dict[str, object]] = []
    for index, text in enumerate(prompts, start=1):
        command = tc.run_command(model, text)
        log_path = model.parent / f"run-{index:02d}.log"
        captured = run_capture(command, log_path=log_path, timeout=900)
        results.append(
            {
                "prompt": text,
                "returncode": captured.returncode,
                "output": captured.stdout.strip(),
                "stderr": captured.stderr.strip(),
                "log": str(log_path),
            }
        )
        if not json_output:
            console.print(f"[bold cyan]Prompt {index}:[/] {text}")
            console.print(captured.stdout.strip() or captured.stderr.strip(), markup=False)

    if json_output:
        typer.echo(json.dumps({"ok": all(r["returncode"] == 0 for r in results), "results": results}, indent=2))
    elif any(r["returncode"] != 0 for r in results):
        raise typer.Exit(1)


@app.command("convert")
def convert(
    source: str = typer.Argument(
        ...,
        help="Hugging Face repo id (`org/model`), `org/model@revision`, or a local model directory.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Exact output directory. Defaults to `out/<model-slug>`.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Output base name. Defaults to the model/repo name.",
    ),
    revision: Optional[str] = typer.Option(
        None,
        "--revision",
        help="Hugging Face revision (branch, tag or commit).",
    ),
    quantization: str = typer.Option(
        DEFAULT_QUANTIZATION,
        "--quantization",
        help="LiteRT quantization recipe, e.g. dynamic_wi8_afp32.",
    ),
    cache_length: int = typer.Option(
        4096,
        "--cache-length",
        min=1,
        help="KV cache length for the exported bundle.",
    ),
    prefill_lengths: str = typer.Option(
        DEFAULT_PREFILLS,
        "--prefill-lengths",
        help="Comma-separated prefill lengths, from largest to smallest.",
    ),
    no_jinja_template: bool = typer.Option(
        False,
        "--no-jinja-template",
        help="Pass --use_jinja_template=False to export_hf. Useful for templates with Python methods.",
    ),
    externalize_embedder: bool = typer.Option(
        False,
        "--externalize-embedder",
        help="Export the embedding table as a separate section to lower peak memory.",
    ),
    smoke_test: bool = typer.Option(
        True,
        "--smoke-test/--no-smoke-test",
        help="Run litert-lm prompts after conversion.",
    ),
    smoke_prompt: List[str] = typer.Option(
        None,
        "--smoke-prompt",
        help="Custom smoke-test prompt. Repeat for multiple prompts.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Fail if inspection or smoke testing fails.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite an existing output/work directory.",
    ),
    clean: bool = typer.Option(
        False,
        "--clean",
        help="Remove the .forge-work intermediate directory after success.",
    ),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Skip Hugging Face metadata lookup (conversion still needs its weights).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the commands without running them.",
    ),
    toolchain: Optional[Path] = typer.Option(
        None,
        "--toolchain",
        help=DEFAULT_TOOLCHAIN_HELP,
    ),
    timeout: int = typer.Option(
        7200,
        "--timeout",
        min=60,
        help="Conversion timeout in seconds.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable result."),
) -> None:
    """Convert a Hugging Face or local PyTorch model into a .litertlm bundle."""
    console = _console(json_output)
    try:
        prefill = parse_prefills(prefill_lengths)
        spec = resolve_source(source, revision)
        slug = _slug_for(spec, name)
        out_dir = (
            output_dir.expanduser().resolve()
            if output_dir is not None
            else (Path.cwd() / "out" / slug).resolve()
        )
        work_dir = out_dir / ".forge-work"

        if out_dir.exists() and any(out_dir.iterdir()) and not force:
            raise ForgeError(
                f"{out_dir} already exists and is not empty. Use --force to reuse it."
            )
        if work_dir.exists() and not force:
            raise ForgeError(
                f"{work_dir} already exists. Use --force to replace it or choose another output."
            )
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)

        metadata = collect_source_metadata(
            spec,
            token=_hf_token(),
            offline=offline,
        )
        warning = architecture_warning(metadata.get("modelType"))
        if warning:
            console.print(f"[yellow]Warning:[/] {warning}")

        tc = Toolchain.detect(toolchain)
        if not dry_run:
            tc.require_convert()
        command = _export_command(
            tc,
            spec,
            work_dir,
            quantization=quantization,
            cache_length=cache_length,
            prefill=prefill,
            no_jinja_template=no_jinja_template,
            externalize_embedder=externalize_embedder,
            allow_missing=dry_run,
        )

        if not json_output:
            console.print(
                Panel.fit(
                    f"[bold]Converting[/] {spec.raw}\n"
                    f"Output: [cyan]{out_dir}[/]\n"
                    f"Quantization: [cyan]{quantization}[/]  "
                    f"Cache: [cyan]{cache_length}[/]  "
                    f"Prefill: [cyan]{prefill}[/]",
                    border_style="cyan",
                )
            )

        if dry_run:
            console.print(f"[bold]$[/] {shell_join(command)}")
            if smoke_test:
                lm = tc.litert_lm or "litert-lm"
                for prompt in (smoke_prompt or list(DEFAULT_PROMPTS)):
                    console.print(
                        f"[bold]$[/] {shell_join([lm, 'run', str(out_dir / f'{slug}.litertlm'), '--prompt', prompt])}"
                    )
            console.print("[dim]Dry run: no files were written.[/]")
            return

        run_streaming(
            command,
            log_path=out_dir / "convert.log",
            console=console,
            timeout=timeout,
        )

        bundles = find_bundles(work_dir) or find_bundles(out_dir)
        if not bundles:
            raise ForgeError(
                f"Conversion finished but no .litertlm file was found under {out_dir}. "
                "Inspect convert.log; the model may be unsupported."
            )
        primary = bundles[0]
        final = out_dir / f"{slug}.litertlm"
        if primary.resolve() != final.resolve():
            if final.exists():
                final.unlink()
            os.replace(primary, final)
        extra_bundles = [path for path in bundles if path.resolve() != primary.resolve()]
        if clean:
            # These live under .forge-work and will be removed at the end.
            extra_bundles = []

        peek_ok = True
        try:
            peek_command = tc.peek_command(final)
            peek_result = run_capture(peek_command, log_path=out_dir / "peek.txt", timeout=300)
            peek_ok = peek_result.returncode == 0
            if not peek_ok:
                console.print(
                    "[yellow]Warning:[/] litert-lm-peek returned a non-zero exit code. "
                    "See peek.txt."
                )
        except ForgeError as error:
            peek_ok = False
            console.print(f"[yellow]Warning:[/] Could not inspect the bundle: {error}")

        smoke_results: list[dict[str, object]] = []
        if smoke_test:
            tc.require_run()
            prompts = smoke_prompt or list(DEFAULT_PROMPTS)
            for index, prompt in enumerate(prompts, start=1):
                console.print(f"[bold cyan]Smoke test {index}/{len(prompts)}[/]")
                captured = run_capture(
                    tc.run_command(final, prompt),
                    log_path=out_dir / f"smoke-{index:02d}.log",
                    timeout=900,
                )
                smoke_results.append(
                    {
                        "prompt": prompt,
                        "returncode": captured.returncode,
                        "output": captured.stdout.strip()[:2000],
                        "stderr": captured.stderr.strip()[:2000],
                    }
                )
                if captured.returncode != 0:
                    console.print(
                        f"[yellow]Smoke test {index} failed (exit {captured.returncode}).[/]"
                    )

        manifest = build_manifest(
            name=slug,
            source=spec,
            metadata=metadata,
            bundle=final,
            quantization=quantization,
            cache_length=cache_length,
            prefill_lengths=prefill,
            extra_bundles=extra_bundles,
            smoke_results=smoke_results,
            toolchain=tc,
            command=command,
            output_dir=out_dir,
        )
        manifest_path = out_dir / "localwarmedge-model.json"
        write_manifest(manifest_path, manifest)

        smoke_failed = any(int(item["returncode"]) != 0 for item in smoke_results)
        if strict and (not peek_ok or smoke_failed):
            raise ForgeError("Strict mode: inspection or smoke testing failed.")

        if clean:
            shutil.rmtree(work_dir, ignore_errors=True)

        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "ok": True,
                        "output": str(final),
                        "manifest": str(manifest_path),
                        "manifestData": manifest,
                    },
                    indent=2,
                )
            )
        else:
            summary = Table(title="Conversion complete", header_style="bold green")
            summary.add_column("Property")
            summary.add_column("Value")
            summary.add_row("Bundle", str(final))
            summary.add_row("Size", f"{human_size(final.stat().st_size)} ({final.stat().st_size} bytes)")
            summary.add_row("SHA-256", str(manifest["file"]["sha256"]))  # type: ignore[index]
            summary.add_row("Manifest", str(manifest_path))
            summary.add_row("Inspect", "passed" if peek_ok else "warning")
            if smoke_results:
                summary.add_row(
                    "Smoke tests",
                    f"{sum(1 for item in smoke_results if int(item['returncode']) == 0)}/"
                    f"{len(smoke_results)} passed",
                )
            console.print(summary)
            console.print(
                "[dim]Copy the .litertlm and localwarmedge-model.json to the phone and import "
                "the bundle in LocalWarmEdge.[/]"
            )
    except ForgeError as error:
        _print_error(str(error), json_output)
        raise typer.Exit(1)


def _slug_for(source: SourceSpec, name: str | None) -> str:
    from .core import slugify

    return slugify(name or source.display_name)


def _export_command(
    toolchain: Toolchain,
    source: SourceSpec,
    work_dir: Path,
    *,
    quantization: str,
    cache_length: int,
    prefill: str,
    no_jinja_template: bool,
    externalize_embedder: bool,
    allow_missing: bool = False,
) -> list[str]:
    torch = toolchain.litert_torch or ("litert-torch" if allow_missing else None)
    if not torch:
        raise ForgeError("litert-torch is not installed.")
    model_arg = str(source.path) if source.kind == "local" else source.repo_id
    if not model_arg:
        raise ForgeError("The source model is empty.")
    command = [
        torch,
        "export_hf",
        "--model",
        model_arg,
        "--output_dir",
        str(work_dir),
        "--bundle_litert_lm",
        "True",
        "--quantization_recipe",
        quantization,
        "--cache_length",
        str(cache_length),
        "--prefill_lengths",
        prefill,
    ]
    if no_jinja_template:
        command.extend(["--use_jinja_template", "False"])
    if externalize_embedder:
        command.extend(["--externalize_embedder", "True"])
    return command


def main() -> None:
    app()


if __name__ == "__main__":
    main()
