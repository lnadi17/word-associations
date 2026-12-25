# LAG — LLM Word Association Generator

Batch word-association generation using [vLLM](https://github.com/vllm-project/vllm), supporting both standard prompting and persona-conditioned prompting via [`Tianyi-Lab/Personas`](https://huggingface.co/datasets/Tianyi-Lab/Personas).

## Requirements

- Python 3.10+
- `vllm`, `torch`, `pandas`, `questionary`
- `datasets` (required for persona mode)

## Quick Start

### Standard Inference (without personas)

Run interactively (prompts for inference mode and model):

```bash
./run.sh          # 2 GPUs (default)
./run_1gpu.sh     # 1 GPU
```

Or pass flags directly:

```bash
./run.sh --no-personas --model_type gemma-4
./run.sh --no-personas --hf_repo Qwen/Qwen3.8-27B-FP8
```

### Verified Models (`vllm2` / `vllm 0.33.0` on 2x A100-40GB, `TP=2` default)

All 12 active models run on 2 GPUs (`tensor_parallel_size: 2`) by default; the 3 smaller models noted below also run on 1 GPU via `./run_1gpu.sh`:

- **Nemotron 3.5:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Nemotron 3:**
  - `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (2 GPUs default; also runs on 1 GPU via `./run_1gpu.sh`)
  - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- **Gemma 4:**
  - `google/gemma-4-E2B-it` (2 GPUs default; also runs on 1 GPU via `./run_1gpu.sh`)
  - `google/gemma-4-E4B-it` (2 GPUs default; also runs on 1 GPU via `./run_1gpu.sh`)
  - `google/gemma-4-12B-it`
  - `google/gemma-4-26B-A4B-it`
  - `google/gemma-4-31B-it`
  - `orcarouter/Gemma-4-26B-A4B-it-Uncensored-FP8` (Marlin linear backend)
- **Qwen 3.8:**
  - `Qwen/Qwen3.8-27B`
  - `Qwen/Qwen3.8-27B-FP8`
  - `orcarouter/Qwen3.8-27B-Uncensored-FP8`

> **Note:** `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration` / `inkling2_loop`) is excluded because it is unsupported in `vllm 0.33.0` / `transformers 5.20.2` and its native mixed NVFP4+MXFP8 checkpoint targets Blackwell/DGX Spark rather than A100 (SM 8.0).

### Optional Runner Flags

`vllm_runner.py` (and `run.sh` / `run_1gpu.sh`) also accept optional flags for smoke testing and batching control:

- `--max_cues N` — Cap number of cues processed (standard or persona mode).
- `--samples_per_cue N` — Variations/personas sampled per cue (default `100`).
- `--max_batches N` — Stop after `N` CSV batches.
- `--output_dir PATH` — Custom output root directory instead of `./outputs/<model>_<timestamp>`.
- `--gpu_memory_utilization FLOAT` — Override vLLM `gpu_memory_utilization`.
- `--persona_chunk_size N` — Max prompts per `llm.generate()` call in persona mode (default `2048`).
- `--include_prompt_text` — Include full `prompt_text` column in persona CSVs (omitted by default to reduce disk usage).

### Persona-Conditioned Inference

1. **Pregenerate a shared, balanced cue-to-persona assignment file** (100 distinct personas per cue; every persona queried almost equally often, grouped by `persona_id` for vLLM prefix caching):

```bash
python ./generate_persona_assignments.py \
  --cues ~/datasets/master_cues.json \
  --output ./persona_assignments.json \
  --seed 42
```

2. **Run inference with personas** (interactive mode asks whether to use personas, lets you pick between `meta_persona` and expansive persona columns from `Tianyi-Lab/Personas`, then selects the model):

```bash
./run.sh
```

Or non-interactively:

```bash
./run.sh --personas \
  --persona_column meta_persona \
  --persona_assignments ./persona_assignments.json \
  --hf_repo google/gemma-4-26B-A4B-it
```

## Outputs

Results are written in batched CSV files (~25,600 rows per file) alongside vLLM logs:

- **Standard mode:** `outputs/<model>_<timestamp>/outputs/<batch>.csv`
  - Columns: `prompt_index, variation_index, cue, prompt_text, response, finish_reason`
- **Persona mode:** `outputs/<model>_personas_<persona_column>_<timestamp>/outputs/<batch>.csv`
  - Columns: `prompt_index, variation_index, persona_id, cue, response, finish_reason` (pass `--include_prompt_text` to restore `prompt_text`)

## Project Structure

- `vllm_runner.py` — Main vLLM batch inference runner.
- `verify_models.py` — Automated CPU & GPU verification suite across standard, `meta_persona`, and expansive persona modes.
- `generate_persona_assignments.py` — Deterministic balanced cue↔persona assignment generator.
- `helper/configs.py` — Model options, vLLM engine configs, per-model env overrides, sampling params, and chat template kwargs (Nemotron, Gemma 4, Qwen 3.8).
- `helper/prompting.py` — Base and persona-conditioned chat prompt templates.
- `helper/personas.py` — Persona dataset loading, column detection, balanced assignment, and persona-grouped batching.
- `helper/cues.py` — Cue dataloader for standard inference.
- `run.sh` / `run_1gpu.sh` — Environment wrapper scripts (forward extra CLI args to `vllm_runner.py`).

## Verification

Run CPU-only config, persona formatting, and tokenizer checks:

```bash
python ./verify_models.py --mode cpu
```

Run end-to-end live GPU smoke tests across standard, `meta_persona`, and expansive persona modes:

```bash
python ./verify_models.py --mode gpu --min_free_gb 37.0
```
