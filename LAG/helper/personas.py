import json
import os
import random
from collections import defaultdict

DEFAULT_PERSONAS_DATASET = "Tianyi-Lab/Personas"
DEFAULT_PERSONAS_SPLIT = "train"
DEFAULT_ASSIGNMENTS_PATH = "./persona_assignments.json"


def load_personas_dataset(
    dataset_name=DEFAULT_PERSONAS_DATASET,
    split=DEFAULT_PERSONAS_SPLIT,
):
    from datasets import load_dataset

    return load_dataset(dataset_name, split=split)


def get_persona_columns(dataset):
    """Return candidate persona columns from the dataset with meta_persona first."""
    all_cols = list(dataset.column_names)
    excluded = {"id", "persona_id", "persona_number", "index", "idx"}
    persona_cols = [
        col
        for col in all_cols
        if "persona" in col.lower() and col.lower() not in excluded
    ]
    if not persona_cols:
        persona_cols = [col for col in all_cols if col.lower() not in excluded]

    # Place meta_persona first if present
    meta_cols = [col for col in persona_cols if col.lower() == "meta_persona"]
    other_cols = [col for col in persona_cols if col.lower() != "meta_persona"]
    return meta_cols + other_cols


def format_persona_value(value):
    """Format a persona cell value (str, dict, list, etc.) into clean prompt text."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            try:
                unwrapped = json.loads(text)
                if isinstance(unwrapped, str):
                    text = unwrapped.strip()
            except json.JSONDecodeError:
                pass
        return text
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            if v is None:
                continue
            formatted = format_persona_value(v)
            if formatted:
                lines.append(f"{k}: {formatted}")
        return "\n".join(lines).strip()
    if isinstance(value, (list, tuple)):
        parts = [format_persona_value(item) for item in value]
        return "\n".join(p for p in parts if p).strip()
    return str(value).strip()


def get_valid_persona_ids(dataset, columns=None):
    """Return row indices that have non-empty values across all specified columns."""
    if columns is None:
        columns = get_persona_columns(dataset)

    num_rows = len(dataset)
    if not columns:
        return list(range(num_rows))

    # Load only the relevant columns for fast filtering
    col_data = {col: dataset[col] for col in columns}
    valid_ids = []
    for idx in range(num_rows):
        if all(bool(format_persona_value(col_data[col][idx])) for col in columns):
            valid_ids.append(idx)
    return valid_ids


def _boundary_safe_deck(persona_ids, total_slots, window_size, rng):
    """
    Build a deck of length `total_slots` from `persona_ids` such that:
    1. Every persona appears either floor(total_slots / P) or ceil(total_slots / P) times.
    2. Every contiguous window of length `window_size` contains `window_size` distinct personas.
    """
    num_personas = len(persona_ids)
    if num_personas < window_size:
        raise ValueError(
            f"Need at least {window_size} valid personas to assign "
            f"{window_size} distinct personas per cue, but only found {num_personas}."
        )

    full_passes, remainder = divmod(total_slots, num_personas)
    deck = []

    if num_personas < 2 * window_size - 1:
        # When P < 2S - 1, repeating the same shuffled order guarantees every
        # contiguous window of length S has distinct elements.
        base_order = list(persona_ids)
        rng.shuffle(base_order)
        for _ in range(full_passes):
            deck.extend(base_order)
        if remainder:
            deck.extend(base_order[:remainder])
        return deck

    # When P >= 2S - 1, each pass can be independently shuffled while ensuring
    # the first (S - 1) items of pass k+1 do not overlap the last (S - 1) items of pass k.
    total_passes = full_passes + (1 if remainder else 0)
    guard = window_size - 1

    for pass_idx in range(total_passes):
        current = list(persona_ids)
        rng.shuffle(current)

        if pass_idx > 0 and guard > 0:
            forbidden = set(deck[-guard:])
            # Find safe swap candidates in current[guard:]
            safe_positions = [
                pos for pos in range(guard, num_personas) if current[pos] not in forbidden
            ]
            safe_iter = iter(safe_positions)
            for pos in range(guard):
                if current[pos] in forbidden:
                    swap_pos = next(safe_iter)
                    current[pos], current[swap_pos] = current[swap_pos], current[pos]

        if pass_idx < full_passes:
            deck.extend(current)
        else:
            deck.extend(current[:remainder])

    return deck


def build_balanced_assignments(cues, persona_ids, samples_per_cue=100, seed=42):
    """
    Assign `samples_per_cue` distinct personas to each cue such that every persona
    is queried floor(total/P) or ceil(total/P) times globally, then group by persona_id.
    """
    rng = random.Random(seed)
    num_cues = len(cues)
    total_slots = num_cues * samples_per_cue

    deck = _boundary_safe_deck(persona_ids, total_slots, samples_per_cue, rng)

    persona_to_cues = defaultdict(list)
    for cue_idx in range(num_cues):
        start = cue_idx * samples_per_cue
        cue_personas = deck[start : start + samples_per_cue]
        if len(set(cue_personas)) != samples_per_cue:
            raise RuntimeError(
                f"Duplicate persona detected for cue index {cue_idx}. "
                "This should never happen."
            )
        for pid in cue_personas:
            persona_to_cues[pid].append(cue_idx)

    counts = [len(persona_to_cues[pid]) for pid in persona_ids]
    min_q, max_q = min(counts), max(counts)
    if max_q - min_q > 1:
        raise RuntimeError(
            f"Unbalanced persona counts: min={min_q}, max={max_q}"
        )

    grouped = [
        {"persona_id": pid, "cue_indices": persona_to_cues[pid]}
        for pid in sorted(persona_to_cues.keys())
    ]
    stats = {
        "num_cues": num_cues,
        "samples_per_cue": samples_per_cue,
        "num_personas": len(persona_ids),
        "total_pairs": total_slots,
        "min_queries_per_persona": min_q,
        "max_queries_per_persona": max_q,
        "seed": seed,
    }
    return grouped, stats


def save_assignments(
    output_path,
    cues,
    grouped_assignments,
    stats,
    dataset_name=DEFAULT_PERSONAS_DATASET,
    split=DEFAULT_PERSONAS_SPLIT,
    cues_file="",
    validated_columns=None,
):
    payload = {
        "metadata": {
            "dataset": dataset_name,
            "split": split,
            "cues_file": cues_file,
            "validated_columns": validated_columns or [],
            **stats,
        },
        "cues": list(cues),
        "assignments": grouped_assignments,
    }
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f)


def load_assignments(assignments_path):
    with open(assignments_path, "r") as f:
        return json.load(f)


def filter_assignments(assignments_data, max_cues=None, samples_per_cue=None):
    """Return a shallow-filtered assignments dict capped by max_cues and/or samples_per_cue."""
    cue_cap = max_cues if (max_cues is not None and max_cues > 0) else None
    sample_cap = (
        samples_per_cue if (samples_per_cue is not None and samples_per_cue > 0) else None
    )
    if cue_cap is None and sample_cap is None:
        return assignments_data

    cue_counts = defaultdict(int)
    filtered_assignments = []

    for entry in assignments_data["assignments"]:
        kept_cues = []
        for cue_idx in entry["cue_indices"]:
            if cue_cap is not None and cue_idx >= cue_cap:
                continue
            if sample_cap is not None and cue_counts[cue_idx] >= sample_cap:
                continue
            kept_cues.append(cue_idx)
            cue_counts[cue_idx] += 1
        if kept_cues:
            filtered_assignments.append(
                {"persona_id": entry["persona_id"], "cue_indices": kept_cues}
            )

    return {
        "metadata": assignments_data.get("metadata", {}),
        "cues": assignments_data["cues"],
        "assignments": filtered_assignments,
    }


def generate_persona_batches(assignments_data, target_batch_size=25600):
    """
    Yield batches of `(persona_id, cue_idx, cue, variation_index)` tuples.
    Keeps all cues for a given persona_id contiguous within the same batch
    to maximize vLLM prefix caching of the persona system prompt.
    """
    cues = assignments_data["cues"]
    assignments = assignments_data["assignments"]

    cue_var_counter = defaultdict(int)
    current_batch = []

    for entry in assignments:
        pid = entry["persona_id"]
        cue_indices = entry["cue_indices"]
        group_items = []
        for cue_idx in cue_indices:
            var_idx = cue_var_counter[cue_idx]
            cue_var_counter[cue_idx] += 1
            group_items.append((pid, cue_idx, cues[cue_idx], var_idx))

        if current_batch and len(current_batch) + len(group_items) > target_batch_size:
            yield current_batch
            current_batch = []

        current_batch.extend(group_items)

    if current_batch:
        yield current_batch
