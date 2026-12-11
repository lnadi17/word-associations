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
./run.sh --no-personas --hf_repo thinkingmachines/Inkling-2-Mini
```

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
  - Columns: `prompt_index, variation_index, persona_id, cue, prompt_text, response, finish_reason`

## Project Structure

- `vllm_runner.py` — Main vLLM batch inference runner.
- `generate_persona_assignments.py` — Deterministic balanced cue↔persona assignment generator.
- `helper/configs.py` — Model options, vLLM engine configs, sampling params, and chat template kwargs (Nemotron, Gemma 4, Qwen 3.8, Inkling 2 Mini).
- `helper/prompting.py` — Base and persona-conditioned chat prompt templates.
- `helper/personas.py` — Persona dataset loading, column detection, balanced assignment, and persona-grouped batching.
- `helper/cues.py` — Cue dataloader for standard inference.
- `run.sh` / `run_1gpu.sh` — Environment wrapper scripts (forward extra CLI args to `vllm_runner.py`).
