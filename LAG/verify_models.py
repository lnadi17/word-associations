import argparse
from collections import defaultdict
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import pandas as pd
from transformers import AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import helper.configs as configs
from helper.cues import generate_dataloader
from helper.personas import (
    DEFAULT_ASSIGNMENTS_PATH,
    DEFAULT_PERSONAS_DATASET,
    DEFAULT_PERSONAS_SPLIT,
    filter_assignments,
    format_persona_value,
    generate_persona_batches,
    get_persona_columns,
    load_assignments,
    load_personas_dataset,
)
from helper.prompting import prepare_conversation, prepare_persona_conversation

THINK_TAG_RE = re.compile(r"<think>|</think>|<\|channel>thought|<channel\|>")
STANDARD_COLUMNS = [
    "prompt_index",
    "variation_index",
    "cue",
    "prompt_text",
    "response",
    "finish_reason",
]
PERSONA_COLUMNS = [
    "prompt_index",
    "variation_index",
    "persona_id",
    "cue",
    "response",
    "finish_reason",
]
PERSONA_COLUMNS_WITH_PROMPT = [
    "prompt_index",
    "variation_index",
    "persona_id",
    "cue",
    "prompt_text",
    "response",
    "finish_reason",
]


def get_all_configured_models():
    return [m for group in configs.model_options.values() for m in group]


def get_required_gpus(model_cfg):
    return max(
        model_cfg.get("tensor_parallel_size", 1),
        model_cfg.get("pipeline_parallel_size", 1),
    )


def select_models(filters, gpu_group):
    models = get_all_configured_models()
    if filters:
        lowered = [f.lower() for f in filters]
        models = [m for m in models if any(tok in m.lower() for tok in lowered)]
    if gpu_group != "all":
        want_gpus = 1 if gpu_group == "1gpu" else 2
        models = [m for m in models if get_required_gpus(configs.models[m]) == want_gpus]
    return models


def query_gpu_memory():
    """Return list of dicts with index, free_mb, and used_mb from nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "free_mb": int(parts[1]),
                    "used_mb": int(parts[2]),
                }
            )
    return gpus


def verify_configs():
    """Ensure model_options, models, and samplers are 1-to-1 consistent."""
    option_models = get_all_configured_models()
    assert len(option_models) == len(set(option_models)), "Duplicate model in model_options"
    assert "thinkingmachines/Inkling-2-Mini" not in option_models, (
        "Inkling-2-Mini must be excluded from active model_options"
    )
    assert set(option_models) == set(configs.models.keys()), (
        f"Mismatch between model_options and models: "
        f"{set(option_models) ^ set(configs.models.keys())}"
    )
    assert set(option_models) == set(configs.samplers.keys()), (
        f"Mismatch between model_options and samplers: "
        f"{set(option_models) ^ set(configs.samplers.keys())}"
    )
    print(f"[PASS] Config consistency check ({len(option_models)} models)")


def verify_persona_pipeline(cues_path, assignments_path):
    """Validate persona column detection, string unescaping, assignment filtering, and cues."""
    ds = load_personas_dataset(DEFAULT_PERSONAS_DATASET, DEFAULT_PERSONAS_SPLIT)
    cols = get_persona_columns(ds)
    assert "persona_number" not in cols, "persona_number should be excluded from persona columns"
    assert cols and cols[0] == "meta_persona", f"Expected meta_persona first, got {cols[:3]}"
    assert len(cols) == 19, f"Expected 19 persona columns, got {len(cols)}: {cols}"

    sample_texts = {}
    for col in cols:
        vals = ds[col][:25]
        for v in vals:
            formatted = format_persona_value(v)
            assert formatted, f"Empty formatted persona in column {col}"
            if col == "meta_persona":
                parsed = json.loads(formatted)
                assert isinstance(parsed, dict), f"meta_persona did not parse to dict: {formatted}"
            else:
                assert not (formatted.startswith('"') and formatted.endswith('"')), (
                    f"Outer quotes left in {col}: {formatted[:80]}"
                )
                assert r"\n" not in formatted and r'\"' not in formatted, (
                    f"Raw JSON escape artifacts left in {col}: {formatted[:120]}"
                )
        sample_texts[col] = format_persona_value(ds[col][0])

    assignments_data = load_assignments(assignments_path)
    filtered = filter_assignments(assignments_data, max_cues=4, samples_per_cue=2)
    batches = list(generate_persona_batches(filtered, target_batch_size=25600))
    items = [item for batch in batches for item in batch]
    assert len(items) == 8, f"Expected 8 filtered persona items, got {len(items)}"

    cue_to_personas = defaultdict(list)
    for pid, cue_idx, _cue, _var_idx in items:
        cue_to_personas[cue_idx].append(pid)
    assert len(cue_to_personas) == 4, f"Expected 4 cues, got {len(cue_to_personas)}"
    for cue_idx, pids in cue_to_personas.items():
        assert len(pids) == 2 and len(set(pids)) == 2, (
            f"Cue {cue_idx} expected 2 distinct personas, got {pids}"
        )

    cue_batches = list(generate_dataloader(cues_path, batch_size=256, max_cues=4))
    assert len(cue_batches) == 1 and len(cue_batches[0]) == 4, (
        f"Expected 1 batch of 4 cues, got {[len(b) for b in cue_batches]}"
    )

    print(
        f"[PASS] Persona pipeline & dataloader check "
        f"({len(cols)} columns, 4x2 filtered assignments, 4-cue dataloader)"
    )
    return sample_texts


def run_cpu_checks(selected_models, cues_path, assignments_path, expansive_column):
    """Run CPU-only config, persona, vLLM ModelConfig, and tokenizer checks."""
    verify_configs()
    sample_texts = verify_persona_pipeline(cues_path, assignments_path)
    assert expansive_column in sample_texts, f"Unknown expansive column: {expansive_column}"

    from vllm.config.model import ModelConfig

    meta_text = sample_texts["meta_persona"]
    exp_text = sample_texts[expansive_column]

    results = []
    for model in selected_models:
        cfg = configs.models[model]
        ct_cfg = configs.chat_templates.get(model, configs.chat_template_default)
        mc_kwargs = {"model": model, "max_model_len": cfg["max_model_len"]}
        if "language_model_only" in cfg:
            mc_kwargs["language_model_only"] = cfg["language_model_only"]

        try:
            mc = ModelConfig(**mc_kwargs)
            tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

            std_convo = prepare_conversation(["sea"])[0]
            meta_convo = prepare_persona_conversation([(0, 0, "sea", 0)], {0: meta_text})[0]
            exp_convo = prepare_persona_conversation([(0, 0, "sea", 0)], {0: exp_text})[0]

            std_prompt = tok.apply_chat_template(
                std_convo, tokenize=False, add_generation_prompt=True, **ct_cfg
            )
            meta_prompt = tok.apply_chat_template(
                meta_convo, tokenize=False, add_generation_prompt=True, **ct_cfg
            )
            exp_prompt = tok.apply_chat_template(
                exp_convo, tokenize=False, add_generation_prompt=True, **ct_cfg
            )

            assert "Input: sea" in std_prompt, "Cue missing in standard prompt"
            assert meta_text in meta_prompt and "Input: sea" in meta_prompt
            assert exp_text in exp_prompt and "Input: sea" in exp_prompt
            assert r"\n" not in exp_prompt and r'\"' not in exp_prompt, (
                "Escaped newline/quote artifact in expansive prompt"
            )

            print(
                f"[PASS] CPU {model} | arch={mc.architecture} | "
                f"gpus={get_required_gpus(cfg)} | max_len={cfg['max_model_len']}"
            )
            results.append((model, "cpu", "PASS", mc.architecture))
        except Exception as exc:
            print(f"[FAIL] CPU {model} | {type(exc).__name__}: {exc}")
            results.append((model, "cpu", "FAIL", f"{type(exc).__name__}: {exc}"))
    return results


def terminate_process_group(proc):
    """Terminate an isolated process group cleanly, escalating to SIGKILL if needed."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def wait_for_gpu_cleanup(baseline_used, timeout_s=10, tolerance_mb=500):
    """Wait for GPU memory usage to return near pre-run baseline."""
    deadline = time.time() + timeout_s
    last_gpus = []
    while True:
        last_gpus = query_gpu_memory()
        leaked = [
            (g["index"], g["used_mb"] - baseline_used[g["index"]])
            for g in last_gpus
            if g["index"] in baseline_used
            and (g["used_mb"] - baseline_used[g["index"]]) > tolerance_mb
        ]
        if not leaked:
            return True, ""
        if time.time() >= deadline:
            return False, f"GPU memory did not return to baseline: delta_mb={leaked}"
        time.sleep(1)


def build_persona_lookup_for_check(assignments_path, persona_column, max_cues, samples_per_cue):
    assignments_data = filter_assignments(
        load_assignments(assignments_path),
        max_cues=max_cues,
        samples_per_cue=samples_per_cue,
    )
    ds = load_personas_dataset(DEFAULT_PERSONAS_DATASET, DEFAULT_PERSONAS_SPLIT)
    col_vals = ds[persona_column]
    lookup = {}
    for entry in assignments_data["assignments"]:
        pid = entry["persona_id"]
        lookup[pid] = format_persona_value(col_vals[pid])
    return lookup


def validate_csv_output(csv_path, mode_name, expected_rows, persona_lookup=None):
    if not os.path.exists(csv_path):
        return False, f"Missing CSV output at {csv_path}"
    df = pd.read_csv(csv_path, keep_default_na=False)
    expected_cols = STANDARD_COLUMNS if mode_name == "standard" else PERSONA_COLUMNS
    if list(df.columns) != expected_cols:
        return False, f"Unexpected columns {list(df.columns)} != {expected_cols}"
    if len(df) != expected_rows:
        return False, f"Unexpected row count {len(df)} != {expected_rows}"

    responses = df["response"].astype(str)
    empty_count = int((responses.str.strip() == "").sum())
    if empty_count:
        return False, f"Found {empty_count} empty responses"

    leak_count = int(responses.str.contains(THINK_TAG_RE).sum())
    if leak_count:
        sample_leak = responses[responses.str.contains(THINK_TAG_RE)].iloc[0][:100]
        return False, f"Found {leak_count} leaked thinking tags (e.g. {sample_leak!r})"

    if mode_name != "standard" and persona_lookup is not None:
        has_prompt_text = "prompt_text" in df.columns
        for _, row in df.iterrows():
            pid = int(row["persona_id"])
            if pid not in persona_lookup:
                return False, f"Unexpected persona_id={pid} not in lookup"
            if not str(row["cue"]).strip():
                return False, f"Empty cue for pid={pid}"
            if has_prompt_text:
                expected_persona = persona_lookup[pid]
                prompt_text = str(row["prompt_text"])
                if expected_persona not in prompt_text:
                    return False, f"Formatted persona text missing from prompt_text for pid={pid}"
                if mode_name == "expansive_persona" and (
                    r"\n" in prompt_text or r'\"' in prompt_text
                ):
                    return False, f"Raw escape artifact found in prompt_text for pid={pid}"

    return True, f"rows={len(df)}, sample={responses.iloc[0][:60]!r}"


def audit_run_dir(audit_dir):
    """Audit a completed full persona run directory and return 0 on pass, 1 on fail."""
    outputs_dir = os.path.join(audit_dir, "outputs")
    csvs = sorted(
        glob.glob(os.path.join(outputs_dir, "*.csv")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
    )
    if not csvs:
        print(f"[FAIL] AUDIT {audit_dir} | No CSV files found in {outputs_dir}")
        return 1

    total_rows = 0
    unique_cues = set()
    unique_personas = set()
    empty_count = 0
    think_leaks = 0
    finish_counts = defaultdict(int)
    samples = []
    expected_cols = None

    for idx, path in enumerate(csvs):
        df = pd.read_csv(path, keep_default_na=False)
        cols = list(df.columns)
        if expected_cols is None:
            if cols not in (PERSONA_COLUMNS, PERSONA_COLUMNS_WITH_PROMPT):
                print(f"[FAIL] AUDIT {audit_dir} | Unexpected columns in {path}: {cols}")
                return 1
            expected_cols = cols
        elif cols != expected_cols:
            print(f"[FAIL] AUDIT {audit_dir} | Inconsistent columns in {path}: {cols} != {expected_cols}")
            return 1

        total_rows += len(df)
        unique_cues.update(df["cue"].astype(str).tolist())
        unique_personas.update(df["persona_id"].tolist())
        resps = df["response"].astype(str)
        empty_count += int((resps.str.strip() == "").sum())
        think_leaks += int(resps.str.contains(THINK_TAG_RE).sum())
        for k, v in df["finish_reason"].value_counts().items():
            finish_counts[str(k)] += int(v)
        if idx == 0:
            samples = df[["persona_id", "cue", "response", "finish_reason"]].head(3).to_dict("records")

    elapsed = "N/A"
    log_path = os.path.join(audit_dir, "logs", "vllm.log")
    if os.path.exists(log_path):
        with open(log_path, "r", errors="replace") as f:
            m = re.search(r"ELAPSED TIME:\s*([^\n]+)", f.read())
            if m:
                elapsed = m.group(1).strip()

    empty_rate = empty_count / total_rows if total_rows else 1.0
    leak_rate = think_leaks / total_rows if total_rows else 1.0
    passed = (
        total_rows == 1221600
        and len(unique_cues) == 12216
        and len(unique_personas) == 48000
        and empty_rate < 0.01
        and leak_rate < 0.01
    )

    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] AUDIT {audit_dir} | csvs={len(csvs)} | rows={total_rows} | "
        f"cues={len(unique_cues)} | personas={len(unique_personas)} | "
        f"empty={empty_count} ({100*empty_rate:.4f}%) | "
        f"think_leaks={think_leaks} ({100*leak_rate:.4f}%) | "
        f"finish={dict(finish_counts)} | elapsed={elapsed}"
    )
    print(f"  samples: {samples}")
    return 0 if passed else 1


def run_gpu_subtest(
    model,
    mode_name,
    persona_column,
    required_gpus,
    visible_gpu_idx,
    args,
    cues_path,
    assignments_path,
    persona_lookup,
):
    tmp_dir = tempfile.mkdtemp(prefix=f"verify_{model.split('/')[-1]}_{mode_name}_")
    baseline = {g["index"]: g["used_mb"] for g in query_gpu_memory()}

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "vllm_runner.py"),
        "--cues",
        cues_path,
        "--hf_repo",
        model,
        "--num_gpus",
        str(required_gpus),
        "--max_cues",
        str(args.max_cues),
        "--samples_per_cue",
        str(args.samples_per_cue),
        "--max_batches",
        "1",
        "--output_dir",
        tmp_dir,
    ]
    if args.gpu_memory_utilization is not None:
        cmd.extend(["--gpu_memory_utilization", str(args.gpu_memory_utilization)])
    if mode_name == "standard":
        cmd.append("--no-personas")
    else:
        cmd.extend(
            [
                "--personas",
                "--persona_column",
                persona_column,
                "--persona_assignments",
                assignments_path,
            ]
        )

    env = os.environ.copy()
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("VLLM_CONFIGURE_LOGGING", "0")
    env.setdefault("OMP_NUM_THREADS", "1")
    if required_gpus == 1 and visible_gpu_idx is not None and "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(visible_gpu_idx)

    start_ts = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=SCRIPT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, _ = proc.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_process_group(proc)
        stdout = proc.stdout.read() if proc.stdout else ""

    elapsed = time.time() - start_ts
    cleaned_ok, cleanup_msg = wait_for_gpu_cleanup(baseline)

    expected_rows = args.max_cues * args.samples_per_cue
    csv_path = os.path.join(tmp_dir, "outputs", "0.csv")

    if timed_out:
        status, detail = "FAIL", f"Timed out after {args.timeout}s (dir={tmp_dir})"
    elif proc.returncode != 0:
        tail = " | ".join((stdout or "").strip().splitlines()[-4:])
        status, detail = "FAIL", f"rc={proc.returncode} ({tail}) (dir={tmp_dir})"
    else:
        valid_ok, valid_msg = validate_csv_output(
            csv_path, mode_name, expected_rows, persona_lookup=persona_lookup
        )
        if not valid_ok:
            status, detail = "FAIL", f"{valid_msg} (dir={tmp_dir})"
        elif not cleaned_ok:
            status, detail = "FAIL", f"{cleanup_msg} (dir={tmp_dir})"
        else:
            status, detail = "PASS", f"{elapsed:.1f}s | {valid_msg}"

    if status == "PASS" and not args.keep_outputs:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return status, detail


def run_gpu_checks(selected_models, args, cues_path, assignments_path):
    """Run live GPU smoke tests across standard, meta_persona, and expansive_persona modes."""
    modes = [
        ("standard", ""),
        ("meta_persona", "meta_persona"),
        ("expansive_persona", args.expansive_column),
    ]
    lookups = {
        "standard": None,
        "meta_persona": build_persona_lookup_for_check(
            assignments_path, "meta_persona", args.max_cues, args.samples_per_cue
        ),
        "expansive_persona": build_persona_lookup_for_check(
            assignments_path, args.expansive_column, args.max_cues, args.samples_per_cue
        ),
    }

    results = []
    min_free_mb = args.min_free_gb * 1024.0
    for model in selected_models:
        required_gpus = get_required_gpus(configs.models[model])
        gpus = query_gpu_memory()
        eligible = [g for g in gpus if g["free_mb"] >= min_free_mb]

        if len(eligible) < required_gpus and not args.force:
            free_summary = ", ".join(
                f"GPU{g['index']}={g['free_mb']/1024:.1f}GiB" for g in gpus
            )
            reason = (
                f"need {required_gpus} GPU(s) >= {args.min_free_gb:.1f}GiB free ({free_summary})"
            )
            for mode_name, _ in modes:
                print(f"[SKIP] GPU {model} [{mode_name}] | {reason}")
                results.append((model, mode_name, "SKIPPED", reason))
            continue

        visible_gpu_idx = None
        if required_gpus == 1 and eligible:
            gpu0 = next((g for g in eligible if g["index"] == 0), None)
            visible_gpu_idx = gpu0["index"] if gpu0 is not None else eligible[0]["index"]

        for mode_name, persona_col in modes:
            status, detail = run_gpu_subtest(
                model=model,
                mode_name=mode_name,
                persona_column=persona_col,
                required_gpus=required_gpus,
                visible_gpu_idx=visible_gpu_idx,
                args=args,
                cues_path=cues_path,
                assignments_path=assignments_path,
                persona_lookup=lookups[mode_name],
            )
            print(f"[{status}] GPU {model} [{mode_name}] | {detail}")
            results.append((model, mode_name, status, detail))
    return results


def print_summary(results):
    print("\n=== VERIFICATION SUMMARY ===")
    counts = defaultdict(int)
    for model, stage, status, detail in results:
        counts[status] += 1
        print(f"{status:7s} | {model:48s} | {stage:18s} | {detail}")
    print(
        f"\nTotals: PASS={counts['PASS']}, FAIL={counts['FAIL']}, SKIPPED={counts['SKIPPED']}"
    )
    return 1 if counts["FAIL"] > 0 else 0


def resolve_local_path(path_value):
    expanded = os.path.expanduser(path_value)
    if os.path.isabs(expanded):
        return expanded
    return os.path.normpath(os.path.join(SCRIPT_DIR, expanded))


def main():
    parser = argparse.ArgumentParser(description="Verify LAG models with and without personas.")
    parser.add_argument("--mode", choices=["cpu", "gpu", "all"], default="cpu")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--gpu_group", choices=["all", "1gpu", "2gpu"], default="all")
    parser.add_argument("--cues", type=str, default="~/datasets/master_cues.json")
    parser.add_argument("--persona_assignments", type=str, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument(
        "--expansive_column",
        type=str,
        default="Llama-3.1-70B-Instruct_descriptive_persona",
    )
    parser.add_argument("--max_cues", type=int, default=4)
    parser.add_argument("--samples_per_cue", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--gpu_memory_utilization", type=float, default=None)
    parser.add_argument("--keep_outputs", action="store_true")
    parser.add_argument("--min_free_gb", type=float, default=30.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--audit_dir",
        type=str,
        default="",
        help="Audit a completed full persona run directory and exit.",
    )
    args = parser.parse_args()

    if args.audit_dir:
        sys.exit(audit_run_dir(resolve_local_path(args.audit_dir)))

    selected_models = select_models(args.models, args.gpu_group)
    if not selected_models:
        print("No models matched the given filters.", file=sys.stderr)
        sys.exit(1)

    cues_path = resolve_local_path(args.cues)
    assignments_path = resolve_local_path(args.persona_assignments)

    results = []
    if args.mode in ("cpu", "all"):
        results.extend(
            run_cpu_checks(selected_models, cues_path, assignments_path, args.expansive_column)
        )
    if args.mode in ("gpu", "all"):
        results.extend(run_gpu_checks(selected_models, args, cues_path, assignments_path))

    sys.exit(print_summary(results))


if __name__ == "__main__":
    main()
