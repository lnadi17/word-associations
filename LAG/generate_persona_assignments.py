import argparse
import json
import os

from helper.personas import (
    DEFAULT_ASSIGNMENTS_PATH,
    DEFAULT_PERSONAS_DATASET,
    DEFAULT_PERSONAS_SPLIT,
    build_balanced_assignments,
    format_persona_value,
    get_persona_columns,
    get_valid_persona_ids,
    load_personas_dataset,
    save_assignments,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pregenerate balanced cue-to-persona assignments for inference."
    )
    parser.add_argument(
        "--cues",
        type=str,
        required=True,
        help="Path to cues JSON file (e.g. ~/datasets/master_cues.json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_ASSIGNMENTS_PATH,
        help=f"Output path for assignment file (default: {DEFAULT_ASSIGNMENTS_PATH}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_PERSONAS_DATASET,
        help=f"Hugging Face personas dataset (default: {DEFAULT_PERSONAS_DATASET}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_PERSONAS_SPLIT,
        help=f"Dataset split (default: {DEFAULT_PERSONAS_SPLIT}).",
    )
    parser.add_argument(
        "--samples_per_cue",
        type=int,
        default=100,
        help="Number of distinct personas assigned per cue (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic assignment (default: 42).",
    )
    parser.add_argument(
        "--columns",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Persona columns that must be non-empty for a persona row to be included. "
            "Defaults to all auto-detected persona columns."
        ),
    )

    args = parser.parse_args()
    cues_path = os.path.expanduser(args.cues)
    with open(cues_path, "r") as f:
        cues = json.load(f)

    print(f"Loaded {len(cues)} cues from {cues_path}")
    print(f"Loading personas dataset {args.dataset} (split={args.split})...")
    dataset = load_personas_dataset(args.dataset, args.split)

    detected_cols = get_persona_columns(dataset)
    print(f"Detected persona columns ({len(detected_cols)}): {detected_cols}")

    columns_to_validate = args.columns if args.columns is not None else detected_cols
    valid_ids = get_valid_persona_ids(dataset, columns=columns_to_validate)

    if len(valid_ids) < args.samples_per_cue and args.columns is None:
        # Report per-column availability to help if an expansive column is sparse
        print(
            f"WARNING: Only {len(valid_ids)} rows are non-empty across ALL detected "
            f"columns {columns_to_validate}."
        )
        for col in detected_cols:
            col_vals = dataset[col]
            non_empty = sum(1 for v in col_vals if format_persona_value(v))
            print(f"  - {col}: {non_empty}/{len(dataset)} non-empty rows")
        raise ValueError(
            "Not enough rows shared across all persona columns. "
            "Re-run with --columns <col1> [col2 ...] to target specific column(s)."
        )

    print(
        f"Using {len(valid_ids)}/{len(dataset)} valid persona rows "
        f"(validated across: {columns_to_validate})"
    )

    grouped, stats = build_balanced_assignments(
        cues=cues,
        persona_ids=valid_ids,
        samples_per_cue=args.samples_per_cue,
        seed=args.seed,
    )

    save_assignments(
        output_path=args.output,
        cues=cues,
        grouped_assignments=grouped,
        stats=stats,
        dataset_name=args.dataset,
        split=args.split,
        cues_file=args.cues,
        validated_columns=columns_to_validate,
    )

    print(f"Saved assignments to {args.output}")
    print(
        f"Summary: {stats['num_cues']} cues x {stats['samples_per_cue']} personas/cue = "
        f"{stats['total_pairs']} total pairs across {stats['num_personas']} personas "
        f"({stats['min_queries_per_persona']}-{stats['max_queries_per_persona']} queries/persona, seed={stats['seed']})."
    )


if __name__ == "__main__":
    main()
