import json
import os

BASE_LORA_SUMMARY_PATH = "./eval_outputs/evaluation_summary.json"
EXTERNAL_OUTPUT_DIR = "./eval_outputs_external"
MERGED_OUTPUT_PATH = "./eval_outputs_external/merged_comparison.json"


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(x: float) -> float:
    return round(float(x) * 100.0, 2)


def build_row_from_base_lora(summary: dict, side: str) -> dict:
    assert side in {"base", "lora"}

    prefix = side
    label = "Base (Qwen2.5-3B)" if side == "base" else "LoRA (Qwen2.5-3B)"

    return {
        "model_name": label,
        "samples_evaluated": summary["samples_evaluated"],
        "structure_correctness_pct": pct(summary["structure_correctness"][f"{prefix}_rate"]),
        "budget_summary_presence_pct": pct(summary["budget_summary_presence"][f"{prefix}_rate"]),
        "estimated_daily_cost_presence_pct": pct(summary["estimated_daily_cost_presence"][f"{prefix}_rate"]),
        "constraint_satisfaction_all_pct": pct(summary["constraint_satisfaction_all"][f"{prefix}_rate"]),
        "constraint_match_rate_pct": pct(summary["constraint_match_rate"][f"{prefix}_rate"]),
        "average_generated_days": round(float(summary["average_generated_days"][prefix]), 2),
        "average_output_length_words": round(float(summary["average_output_length_words"][prefix]), 2),
    }


def build_row_from_external(summary: dict) -> dict:
    return {
        "model_name": summary["model_name"],
        "samples_evaluated": summary["samples_evaluated"],
        "structure_correctness_pct": pct(summary["structure_correctness"]["rate"]),
        "budget_summary_presence_pct": pct(summary["budget_summary_presence"]["rate"]),
        "estimated_daily_cost_presence_pct": pct(summary["estimated_daily_cost_presence"]["rate"]),
        "constraint_satisfaction_all_pct": pct(summary["constraint_satisfaction_all"]["rate"]),
        "constraint_match_rate_pct": pct(summary["constraint_match_rate"]["rate"]),
        "average_generated_days": round(float(summary["average_generated_days"]), 2),
        "average_output_length_words": round(float(summary["average_output_length_words"]), 2),
    }


def main():
    rows = []

    if os.path.exists(BASE_LORA_SUMMARY_PATH):
        base_lora = load_json(BASE_LORA_SUMMARY_PATH)
        rows.append(build_row_from_base_lora(base_lora, "base"))
        rows.append(build_row_from_base_lora(base_lora, "lora"))

    if os.path.isdir(EXTERNAL_OUTPUT_DIR):
        for filename in sorted(os.listdir(EXTERNAL_OUTPUT_DIR)):
            if not filename.endswith("_summary.json"):
                continue
            if filename == "merged_comparison.json":
                continue

            full_path = os.path.join(EXTERNAL_OUTPUT_DIR, filename)
            ext_summary = load_json(full_path)
            if "model_name" in ext_summary:
                rows.append(build_row_from_external(ext_summary))

    merged = {
        "table_rows": rows
    }

    with open(MERGED_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Saved merged comparison file: {MERGED_OUTPUT_PATH}")
    print("\n=== Table Rows ===")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()