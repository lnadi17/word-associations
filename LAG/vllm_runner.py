import argparse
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
START_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")

# UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.


def get_model_name(model):
    return model.split("/")[-1]


def setup_logger(location):
    logging.basicConfig(
        filename=f"{location}/vllm.log",
        filemode="w",
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )


def sanitize_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def main(dataloader, model, model_config, sampler_config, chat_template_config):
    model_name = get_model_name(model)

    output_dir = f"./outputs/{model_name}_{START_TIME}"
    log_output_dir = f"{output_dir}/logs"
    llm_output_dir = f"{output_dir}/outputs"

    for d in [output_dir, log_output_dir, llm_output_dir]:
        os.makedirs(d, exist_ok=True)

    setup_logger(log_output_dir)

    llm = LLM(model=model, **model_config)

    sampling_params = SamplingParams(
        n=SAMPLES_PER_CUE,
        max_tokens=MAX_TOKENS,
        **sampler_config
    )

    tokenizer = llm.get_tokenizer()

    for (batch_idx, batch) in enumerate(dataloader):
        conversations = prepare_conversation(batch)

        prompts = [ tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                    **chat_template_config) for conversation in conversations ]

        outputs = llm.generate(prompts, sampling_params)
        rows = []
        for prompt_idx, req_output in enumerate(outputs):
            for var_idx, completion in enumerate(req_output.outputs):
                rows.append({
                    "prompt_index": prompt_idx,
                    "variation_index": var_idx,
                    "cue" : batch[prompt_idx],
                    "prompt_text": req_output.prompt,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    })
        df = pd.DataFrame(rows)
        df.to_csv(f"./{llm_output_dir}/{batch_idx}.csv", index=False)

    return 0


def main_personas(
    batch_generator,
    persona_lookup,
    persona_column,
    model,
    model_config,
    sampler_config,
    chat_template_config,
):
    model_name = get_model_name(model)
    safe_col = sanitize_name(persona_column)

    output_dir = f"./outputs/{model_name}_personas_{safe_col}_{START_TIME}"
    log_output_dir = f"{output_dir}/logs"
    llm_output_dir = f"{output_dir}/outputs"

    for d in [output_dir, log_output_dir, llm_output_dir]:
        os.makedirs(d, exist_ok=True)

    setup_logger(log_output_dir)
    logging.info(f"Running persona inference with column: {persona_column}")

    llm = LLM(model=model, **model_config)

    sampling_params = SamplingParams(
        n=1,
        max_tokens=MAX_TOKENS,
        **sampler_config
    )

    tokenizer = llm.get_tokenizer()

    for batch_idx, batch_items in enumerate(batch_generator):
        conversations = prepare_persona_conversation(batch_items, persona_lookup)

        prompts = [ tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                    **chat_template_config) for conversation in conversations ]

        outputs = llm.generate(prompts, sampling_params)
        rows = []
        for prompt_idx, (item, req_output) in enumerate(zip(batch_items, outputs)):
            persona_id, _cue_idx, cue, var_idx = item
            completion = req_output.outputs[0]
            rows.append({
                "prompt_index": prompt_idx,
                "variation_index": var_idx,
                "persona_id": persona_id,
                "cue": cue,
                "prompt_text": req_output.prompt,
                "response": completion.text,
                "finish_reason": completion.finish_reason,
                })
        df = pd.DataFrame(rows)
        df.to_csv(f"./{llm_output_dir}/{batch_idx}.csv", index=False)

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

    args = parser.parse_args()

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
        if "pipeline_parallel_size" in model_config.keys():
            print("WARNING USING ONLY ONE GPU")
            model_config["pipeline_parallel_size"] = 1
        if "tensor_parallel_size" in model_config.keys():
            print("WARNING USING ONLY ONE GPU")
            model_config["tensor_parallel_size"] = 1
    torch.set_float32_matmul_precision('high')
    start_time = datetime.now()
    if use_personas:
        target_batch_size = CUES_BATCH_SIZE * SAMPLES_PER_CUE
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
        )
    else:
        dataloader = generate_dataloader(os.path.expanduser(args.cues), batch_size=CUES_BATCH_SIZE)
        outputs = main(dataloader, model, model_config, sampler_config, chat_template_config)
    elapsed_time = datetime.now() - start_time
    logging.info(f"\n====\nELAPSED TIME: {elapsed_time}")
