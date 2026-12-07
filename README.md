<div align="center">

# LiteRT-LM Forge

### Turn Hugging Face and local PyTorch models into `.litertlm` bundles.

A small, scriptable CLI for converting transformer models into
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) containers that run on
Android, iOS, macOS, Windows and Linux.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-AGPL--3.0-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![LiteRT-LM](https://img.shields.io/badge/runtime-LiteRT--LM-FF8A3D)](https://github.com/google-ai-edge/LiteRT-LM)

[Quick start](#quick-start-with-docker) · [Commands](#commands) · [Supported models](#supported-models) · [Manifest](#output-and-manifest) · [Troubleshooting](#troubleshooting)

</div>

---

## Why Forge?

`.litertlm` is not a renamed checkpoint. It is a container that normally needs a
PyTorch-to-LiteRT export, quantization, a tokenizer and a chat template. The official
toolchain is excellent, but it is a pile of Python commands, flags and version
constraints.

Forge gives you one command, a reproducible workspace, an inspection step and a
manifest you can hand to a runtime app:

```bash
litertlm-forge convert google/gemma-3-270m-it -o out/gemma-270m
```

It is designed for the **desktop side** of an on-device AI workflow. The Android
phone is the runtime and import target, not the converter.

## What it does

- `convert` runs the official `litert-torch export_hf` pipeline.
- `inspect` validates the `LITERTLM` header and calls `litert-lm-peek`.
- `run` smoke-tests a bundle with `litert-lm`.
- `doctor` checks the host, RAM, disk, Hugging Face token and toolchain.
- Writes `localwarmedge-model.json` with source, license, hash, size, quantization,
  tool versions and smoke-test results.
- Streams conversion logs and supports a dry run.
- Ships with a Docker image containing the heavy toolchain.

## Requirements

| Requirement | Details |
| --- | --- |
| OS | **Linux x86-64/arm64** is the primary conversion host. macOS arm64 works experimentally. Windows should use **WSL2 Ubuntu** or **Docker**. |
| Python | 3.10+; **3.11 recommended** |
| RAM | 8 GB minimum for tiny models. 1–2B conversions often need 16–32 GB; some recipes peak at 25–64 GB. |
| Disk | 2–3 GB for dependencies, plus model weights and 2–3× the model size in temporary files. |
| Hugging Face | `HF_TOKEN` only for gated/private models. Never pass tokens as command-line arguments. |
| Docker | Optional, recommended for Windows and reproducible Linux builds. |

> The official converter is Linux-first. Native Windows conversion is not supported
> by the upstream toolchain. Use WSL2 or the Docker image on Windows.

## Quick start with Docker

Build the image once:

```bash
git clone https://github.com/host4ideas/litertlm-forge.git
cd litertlm-forge
docker build -t litertlm-forge .
```

The image is large because it contains PyTorch and the LiteRT converter. For a
reproducible build, pin the three upstream packages:

```bash
docker build \
  --build-arg LITERT_TORCH_VERSION=0.10.0 \
  --build-arg LITERT_LM_BUILDER_VERSION=0.20.1 \
  --build-arg LITERT_LM_VERSION=0.20.1 \
  -t litertlm-forge .
```

Convert an open model:

```bash
mkdir -p out models
docker run --rm -it \
  -v "$PWD/out:/out" \
  -v "$PWD/models:/models" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  litertlm-forge convert google/gemma-3-270m-it -o /out/gemma-270m
```

For a gated model, add your token to the environment:

```bash
export HF_TOKEN=hf_...
docker run --rm -it \
  -v "$PWD/out:/out" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN \
  litertlm-forge convert google/gemma-3-1b-it -o /out/gemma-1b
```

Inspect and test the result:

```bash
docker run --rm -v "$PWD/out:/out" \
  litertlm-forge inspect /out/gemma-270m/gemma-270m.litertlm

docker run --rm -it -v "$PWD/out:/out" \
  litertlm-forge run /out/gemma-270m/gemma-270m.litertlm \
  --prompt "What is the capital of France?"
```

If you run Docker as a non-root user, add `--user "$(id -u):$(id -g)"` and make
sure the mounted `out` directory is writable.

## Quick start without Docker

Linux or macOS:

```bash
git clone https://github.com/host4ideas/litertlm-forge.git
cd litertlm-forge

python3.11 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
pip install -r requirements-toolchain.txt

litertlm-forge doctor
litertlm-forge convert google/gemma-3-270m-it -o out/gemma-270m
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
uv pip install -r requirements-toolchain.txt
litertlm-forge doctor
```

On Windows, open **WSL2 Ubuntu** and follow the Linux instructions. Docker is the
recommended path if you do not want to manage WSL Python environments.

## Commands

### `litertlm-forge doctor`

Checks OS, Python, CPU, RAM, free disk, Hugging Face token and the three external
tools.

```bash
litertlm-forge doctor
litertlm-forge doctor --json
```

### `litertlm-forge convert`

```bash
litertlm-forge convert <source> [options]
```

`<source>` can be:

- a Hugging Face repo id: `google/gemma-3-270m-it`
- a repo id pinned to a revision: `google/gemma-3-270m-it@main`
- a local directory containing `config.json` and safetensors weights

Common options:

| Option | Default | Description |
| --- | --- | --- |
| `-o, --output-dir` | `out/<slug>` | Exact output directory |
| `--name` | source name | Output base name |
| `--revision` | `main` | Hugging Face revision |
| `--quantization` | `dynamic_wi8_afp32` | Quantization recipe |
| `--cache-length` | `4096` | KV cache length |
| `--prefill-lengths` | `1024,512,256,128,64,32,16,8,4,2,1` | Prefill ladder |
| `--externalize-embedder` | off | Lower peak memory by exporting the embedding separately |
| `--no-jinja-template` | off | Pass `--use_jinja_template=False` for templates with Python methods |
| `--smoke-test / --no-smoke-test` | on | Run `litert-lm` after conversion |
| `--smoke-prompt` | built-in prompts | Repeat for multiple prompts |
| `--strict` | off | Fail if inspection or smoke testing fails |
| `--force` | off | Reuse an existing output/work directory |
| `--clean` | off | Remove `.forge-work` after success |
| `--offline` | off | Skip Hugging Face metadata lookup |
| `--dry-run` | off | Print commands without running them |
| `--toolchain PATH` | current env | Virtualenv containing the conversion tools |
| `--timeout SECONDS` | `7200` | Conversion timeout |
| `--json` | off | Machine-readable result |

Examples:

```bash
# Small open model
litertlm-forge convert HuggingFaceTB/SmolLM2-135M-Instruct -o out/smollm2

# Local fine-tune
litertlm-forge convert ./my-merged-model -o out/my-model

# Pin a revision and use a longer cache
litertlm-forge convert Qwen/Qwen3-0.6B@main --cache-length 8192 -o out/qwen3

# Lower peak memory during export
litertlm-forge convert Qwen/Qwen3-0.6B --externalize-embedder -o out/qwen3

# A model whose vendor template uses Python methods
litertlm-forge convert org/model --no-jinja-template -o out/model

# Inspect the plan without converting
litertlm-forge convert org/model --dry-run
```

### `litertlm-forge inspect`

```bash
litertlm-forge inspect out/gemma-270m/gemma-270m.litertlm
litertlm-forge inspect model.litertlm --unpack unpacked/
```

It checks the `LITERTLM` magic/version/header offset before running
`litert-lm-peek`, then prints the container sections.

### `litertlm-forge run`

```bash
litertlm-forge run model.litertlm --prompt "Hello!"
litertlm-forge run model.litertlm \
  --prompt "What is 17 + 25?" \
  --prompt "Write a haiku about phones."
```

The run command uses the CPU backend and a 2048-token limit by default so it works
in CI and Docker. Use `litert-lm` directly for GPU benchmarking or interactive chat.

## How it works

```text
Hugging Face repo / local safetensors
                  │
                  ▼
        litert-torch export_hf
   torch.export → LiteRT → quantize
   + prefill/decode + KV cache
   + tokenizer + chat template
                  │
                  ▼
        .litertlm container
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
 litert-lm-peek        litert-lm run
 inspect sections      smoke-test prompts
        │                   │
        └─────────┬─────────┘
                  ▼
   localwarmedge-model.json
   hash · size · source · license
   toolchain · smoke results
```

Forge does not reimplement the converter. It orchestrates the official tools,
captures the environment and adds reproducibility, validation and a manifest.

## Output and manifest

A successful conversion produces:

```text
out/gemma-270m/
├── gemma-270m.litertlm
├── localwarmedge-model.json
├── convert.log
├── peek.txt
├── smoke-01.log
├── smoke-02.log
├── smoke-03.log
└── .forge-work/          # intermediate export files; remove with --clean
```

The manifest is designed for runtime apps:

```json
{
  "format": "localwarmedge-model/1",
  "name": "gemma-270m",
  "createdAt": "2026-12-07T12:00:00+00:00",
  "source": {
    "input": "google/gemma-3-270m-it",
    "kind": "huggingface",
    "repoId": "google/gemma-3-270m-it",
    "revision": "commit-sha",
    "modelType": "gemma3",
    "license": "gemma",
    "gated": true
  },
  "file": {
    "name": "gemma-270m.litertlm",
    "path": "/out/gemma-270m/gemma-270m.litertlm",
    "sha256": "…",
    "sizeBytes": 123456789,
    "size": "117.7 MB"
  },
  "runtime": {
    "quantization": "dynamic_wi8_afp32",
    "cacheLength": 4096,
    "prefillLengths": "1024,512,256,128,64,32,16,8,4,2,1"
  },
  "toolchain": {
    "litertTorch": "litert-torch 0.9.4",
    "litertLm": "litert-lm 0.20.1",
    "litertLmPeek": "…"
  },
  "smokeTest": [
    {
      "prompt": "Reply with exactly: LOCALWARMEDGE_OK",
      "returncode": 0,
      "output": "LOCALWARMEDGE_OK"
    }
  ]
}
```

Copy the `.litertlm` and its manifest to the phone. LocalWarmEdge can import the
bare bundle today; the manifest is ready for richer source/license/size/quantization
display and validation in the runtime app.

## Supported models

The official export path documents these dense families:

| Family | Status |
| --- | --- |
| Gemma 3 / 3n / 4 | Supported |
| Llama | Supported |
| Mistral | Supported |
| Qwen 2 / 2.5 / 3 | Supported |
| SmolLM3 | Supported |
| LFM2 / LFM3, Granite, Zamba2, Nemotron-H | Hybrid/stateful; experimental, needs executor metadata |
| Mixtral, Qwen3-MoE, DeepSeek MoE/MLA | High-risk or unsupported by the standard path |

Architecture support changes with `litert-torch` releases. The converter is the
source of truth; Forge only warns before conversion.

### Source format caveats

- **Hugging Face / PyTorch safetensors** are the supported input.
- **LoRA/fine-tunes** must be merged into the base weights first.
- **GGUF and ONNX** are not direct inputs. Convert to a Hugging Face PyTorch
  checkpoint first.
- **Gated models** need `HF_TOKEN` and license acceptance on Hugging Face.
- **Vision/audio** bundles may need additional sections and backends; this CLI
  focuses on text LLM/VLM bundles for LocalWarmEdge.

## Memory and disk guidance

These are practical starting points, not guarantees:

| Model size | Host RAM | Notes |
| --- | --- | --- |
| 135–300M | 8–12 GB | Good first conversion |
| 0.6–1.5B | 16–32 GB | Close other apps; use `--externalize-embedder` if needed |
| 2–4B | 32–64 GB | Workstation recommended |
| 7B+ | 64 GB+ | Check the specific recipe and quantization |

The output `.litertlm` is typically smaller than the source checkpoint after int8
quantization, but the workspace can hold source weights, TFLite graphs and
temporary files at the same time.

## Security and licensing

- Store Hugging Face tokens in `HF_TOKEN` or the Hugging Face CLI, never in a
  command line that ends up in shell history.
- Forge never uploads model weights. Conversion is local.
- The manifest records the source revision and license, but you are responsible
  for complying with the model license when you copy or redistribute the bundle.
- Treat model repositories and custom code as untrusted. Forge runs the pinned
  converter tools, not arbitrary repo scripts.

## Development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
```

The test suite covers name sanitization, header validation, bundle discovery,
source resolution, architecture warnings and CLI help/version. The heavy converter
is optional for unit tests.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `litert-torch is not installed` | `pip install -r requirements-toolchain.txt`, or use Docker |
| `No module named litert_lm_builder` | Reinstall `litert-lm-builder` in the same environment |
| Conversion runs out of memory | Use a smaller model, `--externalize-embedder`, or a machine with more RAM |
| First message crashes or the template fails | Try `--no-jinja-template`; inspect the template in `peek.txt` |
| `No .litertlm file was found` | Read `convert.log`; the architecture may be unsupported |
| Windows converter errors | Use WSL2 Ubuntu or Docker; native Windows is not supported upstream |
| Docker output is root-owned | Add `--user "$(id -u):$(id -g)"` |
| Need a reproducible build | Pin the three versions in `requirements-toolchain.txt` and the Docker build args |

## License

GNU Affero General Public License v3.0 (**AGPL-3.0-only**). See [LICENSE](LICENSE)
and the [license-change notice](LICENSE-CHANGE.md).

If you run a modified version as a network service, the AGPL requires you to offer
the corresponding source to its users.

Forge is an independent helper around Google's LiteRT/LiteRT-LM tooling. LiteRT,
LiteRT-LM and model weights remain subject to their own licenses.
