import argparse
from contextlib import contextmanager
import gc
import logging
import os
import re
import sys
from datetime import datetime

import questionary 
import pandas as pd

import torch
from vllm import LLM, SamplingParams

from helper.prompting import prepare_conversation, prepare_persona_conversation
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
import helper.configs as configs

MAX_TOKENS = 256
SAMPLES_PER_CUE = 100
CUES_BATCH_SIZE = 256
DEFAULT_PERSONA_CHUNK_SIZE = 2048
START_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")

# UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.


def get_model_name(model):
    return model.split("/")[-1]


def setup_logger(location):
    logging.basicConfig(
        filename=os.path.join(location, "vllm.log"),
        filemode="w",
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
        force=True,
    )


def sanitize_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def prepare_output_dirs(default_dir_name, output_dir=""):
    root_dir = (
        os.path.expanduser(output_dir)
        if output_dir
        else os.path.join(".", "outputs", default_dir_name)
    )
    log_output_dir = os.path.join(root_dir, "logs")
    llm_output_dir = os.path.join(root_dir, "outputs")
    for d in [root_dir, log_output_dir, llm_output_dir]:
        os.makedirs(d, exist_ok=True)
    setup_logger(log_output_dir)
    return llm_output_dir


def apply_model_env_vars(model):
    for key, value in configs.model_env_vars.get(model, {}).items():
        if key not in os.environ:
            os.environ[key] = str(value)
            logging.info("Applied model env override %s=%s for %s", key, value, model)


def shutdown_llm(llm):
    if llm is None:
        return
    try:
        engine = getattr(llm, "llm_engine", None)
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
    except Exception:
        logging.exception("Error while shutting down vLLM engine_core")
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@contextmanager
def managed_llm(model, model_config):
    apply_model_env_vars(model)
    llm = None
    try:
        llm = LLM(model=model, **model_config)
        yield llm
    finally:
        shutdown_llm(llm)


def render_prompts(tokenizer, conversations, chat_template_config):
    return [
        tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_config,
        )
        for conversation in conversations
    ]


def main(
    dataloader,
    model,
    model_config,
    sampler_config,
    chat_template_config,
    samples_per_cue=SAMPLES_PER_CUE,
    max_batches=None,
    output_dir="",
):
    model_name = get_model_name(model)
    llm_output_dir = prepare_output_dirs(f"{model_name}_{START_TIME}", output_dir)

    sampling_params = SamplingParams(
        n=samples_per_cue,
        max_tokens=MAX_TOKENS,
        **sampler_config,
    )

    with managed_llm(model, model_config) as llm:
        tokenizer = llm.get_tokenizer()

        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and max_batches > 0 and batch_idx >= max_batches:
                break

            conversations = prepare_conversation(batch)
            prompts = render_prompts(tokenizer, conversations, chat_template_config)

            outputs = llm.generate(prompts, sampling_params)
            rows = []
            for prompt_idx, req_output in enumerate(outputs):
                for var_idx, completion in enumerate(req_output.outputs):
                    rows.append({
                        "prompt_index": prompt_idx,
                        "variation_index": var_idx,
                        "cue": batch[prompt_idx],
                        "prompt_text": req_output.prompt,
                        "response": completion.text,
                        "finish_reason": completion.finish_reason,
                    })
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(llm_output_dir, f"{batch_idx}.csv"), index=False)

    return 0


def main_personas(
    batch_generator,
    persona_lookup,
    persona_column,
    model,
    model_config,
    sampler_config,
    chat_template_config,
    max_batches=None,
    output_dir="",
    persona_chunk_size=DEFAULT_PERSONA_CHUNK_SIZE,
    include_prompt_text=False,
):
    model_name = get_model_name(model)
    safe_col = sanitize_name(persona_column)
    llm_output_dir = prepare_output_dirs(
        f"{model_name}_personas_{safe_col}_{START_TIME}",
        output_dir,
    )
    logging.info(f"Running persona inference with column: {persona_column}")

    sampling_params = SamplingParams(
        n=1,
        max_tokens=MAX_TOKENS,
        **sampler_config,
    )

    with managed_llm(model, model_config) as llm:
        tokenizer = llm.get_tokenizer()

        for batch_idx, batch_items in enumerate(batch_generator):
            if max_batches is not None and max_batches > 0 and batch_idx >= max_batches:
                break

            rows = []
            for chunk_start in range(0, len(batch_items), persona_chunk_size):
                chunk_items = batch_items[chunk_start : chunk_start + persona_chunk_size]
                conversations = prepare_persona_conversation(chunk_items, persona_lookup)
                prompts = render_prompts(tokenizer, conversations, chat_template_config)

                outputs = llm.generate(prompts, sampling_params)
                for local_idx, (item, req_output) in enumerate(zip(chunk_items, outputs)):
                    persona_id, _cue_idx, cue, var_idx = item
                    completion = req_output.outputs[0]
                    row = {
                        "prompt_index": chunk_start + local_idx,
                        "variation_index": var_idx,
                        "persona_id": persona_id,
                        "cue": cue,
                    }
                    if include_prompt_text:
                        row["prompt_text"] = req_output.prompt
                    row["response"] = completion.text
                    row["finish_reason"] = completion.finish_reason
                    rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(llm_output_dir, f"{batch_idx}.csv"), index=False)

    return 0

if "__main__" == __name__:
    parser = argparse.ArgumentParser("vLLM runner")
    parser.add_argument("--cues", type=str, default="")
    parser.add_argument("--model_type", type=str, default="")
    parser.add_argument("--hf_repo", type=str, default="")
    parser.add_argument("--num_gpus", type=int, default=2)
    parser.add_argument(
        "--personas",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run inference with personas (--personas) or without (--no-personas). Prompts interactively if omitted.",
    )
    parser.add_argument("--personas_dataset", type=str, default=DEFAULT_PERSONAS_DATASET)
    parser.add_argument("--personas_split", type=str, default=DEFAULT_PERSONAS_SPLIT)
    parser.add_argument("--persona_column", type=str, default="")
    parser.add_argument("--persona_assignments", type=str, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--samples_per_cue", type=int, default=SAMPLES_PER_CUE)
    parser.add_argument("--max_cues", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--gpu_memory_utilization", type=float, default=None)
    parser.add_argument("--persona_chunk_size", type=int, default=DEFAULT_PERSONA_CHUNK_SIZE)
    parser.add_argument(
        "--include_prompt_text",
        action="store_true",
        default=False,
        help="Include full prompt_text column in persona CSVs (omitted by default to reduce disk usage).",
    )

    args = parser.parse_args()

    if args.samples_per_cue <= 0:
        parser.error("--samples_per_cue must be > 0.")
    if args.persona_chunk_size <= 0:
        parser.error("--persona_chunk_size must be > 0.")

    if args.personas is None:
        mode = questionary.select(
            message="select inference mode",
            choices=["without personas", "with personas"],
        ).ask()
        if mode is None:
            sys.exit(0)
        use_personas = mode == "with personas"
    else:
        use_personas = args.personas

    assignments_data = None
    persona_lookup = None
    persona_column = args.persona_column

    if use_personas:
        assignments_path = os.path.expanduser(args.persona_assignments)
        if not os.path.exists(assignments_path):
            cues_hint = args.cues or "~/datasets/master_cues.json"
            print(
                f"ERROR: Persona assignment file not found at '{assignments_path}'.\n"
                f"Generate it first with:\n"
                f"  python ./generate_persona_assignments.py "
                f"--cues {cues_hint} --output {args.persona_assignments} "
                f"--dataset {args.personas_dataset} --split {args.personas_split}",
                file=sys.stderr,
            )
            sys.exit(1)

        assignments_data = load_assignments(assignments_path)
        meta = assignments_data.get("metadata", {})
        if (
            meta.get("dataset")
            and meta.get("dataset") != args.personas_dataset
        ):
            print(
                f"WARNING: Assignments were generated for dataset '{meta.get('dataset')}', "
                f"but --personas_dataset is '{args.personas_dataset}'."
            )

        if args.max_cues is not None or args.samples_per_cue != SAMPLES_PER_CUE:
            assignments_data = filter_assignments(
                assignments_data,
                max_cues=args.max_cues,
                samples_per_cue=args.samples_per_cue,
            )

        print(f"Loading personas dataset {args.personas_dataset} (split={args.personas_split})...")
        personas_dataset = load_personas_dataset(args.personas_dataset, args.personas_split)
        available_columns = get_persona_columns(personas_dataset)

        if persona_column == "":
            persona_column = questionary.select(
                message="select persona type",
                choices=available_columns,
            ).ask()
            if persona_column is None:
                sys.exit(0)
        elif persona_column not in personas_dataset.column_names:
            print(
                f"ERROR: Persona column '{persona_column}' not found in dataset. "
                f"Available columns: {personas_dataset.column_names}",
                file=sys.stderr,
            )
            sys.exit(1)

        col_values = personas_dataset[persona_column]
        persona_lookup = {}
        missing_ids = []
        for entry in assignments_data["assignments"]:
            pid = entry["persona_id"]
            if pid < 0 or pid >= len(col_values):
                print(
                    f"ERROR: persona_id {pid} in '{assignments_path}' is out of range "
                    f"for dataset length {len(col_values)}.",
                    file=sys.stderr,
                )
                sys.exit(1)
            text = format_persona_value(col_values[pid])
            if not text:
                missing_ids.append(pid)
            persona_lookup[pid] = text

        if missing_ids:
            cues_hint = args.cues or "~/datasets/master_cues.json"
            print(
                f"ERROR: {len(missing_ids)} assigned persona_ids have empty text in column "
                f"'{persona_column}' (first few: {missing_ids[:5]}).\n"
                f"Regenerate assignments with:\n"
                f"  python ./generate_persona_assignments.py "
                f"--cues {cues_hint} --output {args.persona_assignments} "
                f"--columns {persona_column}",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        if not args.cues:
            parser.error("--cues is required when running without personas.")

    if(args.hf_repo != ""):
        model = args.hf_repo
    else:
        if (args.model_type == ""):
            model_type = questionary.select(message="select model type",
                                            choices= list(configs.model_options.keys())).ask()
            if model_type is None:
                sys.exit(0)
        else:
            model_type = args.model_type

        model = questionary.select(message="select particular model",
                                   choices=configs.model_options[model_type]).ask()
        if model is None:
            sys.exit(0)

    if model in configs.models.keys():
        model_config = dict(configs.models[model])
        sampler_config = dict(configs.samplers[model])
    else:
        print("USING DEFAULT CONFIG: USE ONLY FOR DEBUG!")
        model_config = dict(configs.model_default)
        sampler_config = dict(configs.sampler_default)
    chat_template_config = dict(
        configs.chat_templates.get(model, configs.chat_template_default)
    )
    if (args.num_gpus == 1):
        if model_config.get("pipeline_parallel_size", 1) > 1:
            print("WARNING USING ONLY ONE GPU")
            model_config["pipeline_parallel_size"] = 1
        if model_config.get("tensor_parallel_size", 1) > 1:
            print("WARNING USING ONLY ONE GPU")
            model_config["tensor_parallel_size"] = 1
    if args.gpu_memory_utilization is not None:
        model_config["gpu_memory_utilization"] = args.gpu_memory_utilization
    torch.set_float32_matmul_precision('high')
    start_time = datetime.now()
    if use_personas:
        target_batch_size = CUES_BATCH_SIZE * args.samples_per_cue
        batch_generator = generate_persona_batches(
            assignments_data,
            target_batch_size=target_batch_size,
        )
        outputs = main_personas(
            batch_generator,
            persona_lookup,
            persona_column,
            model,
            model_config,
            sampler_config,
            chat_template_config,
            max_batches=args.max_batches,
            output_dir=args.output_dir,
            persona_chunk_size=args.persona_chunk_size,
            include_prompt_text=args.include_prompt_text,
        )
    else:
        dataloader = generate_dataloader(
            os.path.expanduser(args.cues),
            batch_size=CUES_BATCH_SIZE,
            max_cues=args.max_cues,
        )
        outputs = main(
            dataloader,
            model,
            model_config,
            sampler_config,
            chat_template_config,
            samples_per_cue=args.samples_per_cue,
            max_batches=args.max_batches,
            output_dir=args.output_dir,
        )
    elapsed_time = datetime.now() - start_time
    logging.info(f"\n====\nELAPSED TIME: {elapsed_time}")
