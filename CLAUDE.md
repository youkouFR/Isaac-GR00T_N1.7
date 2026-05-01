# AGENTS.md — Isaac GR00T N1.7

## Setup

- **Clone with git-lfs:** `sudo apt install git-lfs && git lfs install` before cloning. The `demo_data/` parquet files require it.
- **Install:** `uv sync --python 3.10 --all-extras`
- **Verify:** `uv run python -c "import gr00t; print('GR00T installed successfully')"`

## Lint, Build, Test

```bash
# Lint + format check (also pre-commit hook)
ruff check . && ruff format --check .

# CPU tests (GPU tests require --m gpu)
python -m pytest tests/ -m "not gpu" -v --timeout=300

# Build package
uv build

# Validate lockfile
uv lock --locked
```

Order: lint → typecheck → test (lint and typecheck run separately in CI via `ruff check` and `ruff format --check`).

## Platform Gotchas

- **CUDA 13.x (Thor, Spark):** PyTorch 2.7 pins Triton 3.3.1 which doesn't support CUDA major version 13. Run once: `uv run bash scripts/patch_triton_cuda13.sh`
- **GB300 (sm_103):** Triton 3.3.1 doesn't support sm_103. Use PyTorch eager mode or TensorRT inference instead.
- **aarch64 (Thor, Orin, Spark):** `torchcodec` is the only supported video backend. `install_deps.sh` auto-installs a prebuilt wheel; a `NotImplementedError` from video means it failed.
- **flash-attn on every `uv run`:** Normal — `uv` re-validates the cached wheel URL. The wheel is already cached locally. Suppress by removing the URL entry from `pyproject.toml` after install (but then `uv lock` will rebuild from source).
- **CUDA_HOME unset during fine-tune:** `bash scripts/deployment/dgpu/install_deps.sh` once, or `export CUDA_HOME=/usr/local/cuda`.

## Entry Points

- Fine-tune: `bash examples/finetune.sh` with args or directly:
  - Single GPU: `CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py ...`
  - Multi-GPU: `uv run torchrun --nproc_per_node=N ... gr00t/experiment/launch_finetune.py ...`
- Inference server: `uv run python gr00t/eval/run_gr00t_server.py --model-path <path> --embodiment-tag <tag>`
- Open-loop eval: `uv run python gr00t/eval/open_loop_eval.py --dataset-path <path> --embodiment-tag <tag> --model-path <path>`
- Standalone inference: `uv run python scripts/deployment/standalone_inference_script.py ...`

## Data & Model Quirks

- **LIBERO checkpoints** use nested folder structure in HuggingFace. `--model-path` doesn't support nested paths — download first with `uv run hf download nvidia/GR00T-N1.7-LIBERO --include "libero_10/*" --local-dir checkpoints/GR00T-N1.7-LIBERO`, then pass `checkpoints/GR00T-N1.7-LIBERO/libero_10`.
- **Embodiment tags** are case-insensitive. The tag determines modality config (state/action keys, normalization).
- **Demo datasets** live in `demo_data/` (droid_sample, libero_demo, cube_to_bowl_5, etc.) — no download needed.
- **`--state_dropout_prob`** controls state input dropout during training (default CLI: 0.2). Benchmark scripts override this per suite: LIBERO 10-Long 0.2, SimplerEnv Bridge 0.8, SimplerEnv Fractal 0.5. Adjust based on proprioceptive state reliance.

## Architecture Notes

- Sim benchmark env_name prefix and `EmbodimentTag` value often differ. Example: `"libero_sim"` maps to `EmbodimentTag.LIBERO_PANDA`. Don't assume they match. Register new benchmarks in `gr00t/eval/sim/env_utils.py` (`ENV_PREFIX_TO_EMBODIMENT_TAG`).
- `--dataset-path <DATASET_PATH>` (without `--model-path`) on the policy server acts as `ReplayPolicy` — replays recorded actions from the dataset for environment debugging.
- `PYTHONPATH: .` is set in CI and required for imports (`tests/` is appended via `pyproject.toml [tool.pytest.ini_options]`).

## Package & Dependency Notes

- Python 3.10 on dGPU/Orin; Python 3.12 on Thor/Spark.
- DeepSpeed has no aarch64 Linux wheel; excluded by `platform_machine` marker in pyproject.toml.
- `tensorrt-cu12` for x86_64, `tensorrt-cu13` for aarch64.
- `ruff` rules: E, F, I (ignores E501). Config in `pyproject.toml [tool.ruff]`.
- **No pre-commit config file** shipped — CI runs `ruff check` and `ruff format --check` directly. Run these before committing.