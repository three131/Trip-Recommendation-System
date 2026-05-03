import csv
import gc
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# =========================
# 1. Paths / Config
# =========================
SCRIPT_DIR = Path(__file__).resolve().parent
CWD = Path.cwd()

TEST_FILE = os.environ.get("TEST_FILE", "travel_dataset_test1_test_pc.jsonl")

# 全量评估设为 None；调试时可改成 5/10
MAX_TEST_SAMPLES = 5

# 打印前几条详细样例（不会影响文件保存）
PRINT_FIRST_N = 120

# 评估结果输出目录
EVAL_OUTPUT_DIR = os.environ.get("EVAL_OUTPUT_DIR", "./eval_outputs")
DETAIL_CSV_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_details.csv")
DETAIL_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_details.json")
SUMMARY_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_summary.json")


# =========================
# 2. External model config
# =========================
MODELS: Dict[str, Dict[str, Any]] = {
    "qwen2_5_7b": {
        "display_name": "Qwen2.5-7B-Instruct",
        "env_var": "QWEN7B_MODEL_DIR",
        "candidates": [
            "./base_model/Qwen2.5-7B-Instruct",
            "base_model/Qwen2.5-7B-Instruct",
            "/base_model/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ],
        "use_chat_template": True,
        "trust_remote_code": True,
    },
    "llama3_1_8b": {
        "display_name": "Llama-3.1-8B-Instruct",
        "env_var": "LLAMA8B_MODEL_DIR",
        "candidates": [
            "./base_model/Meta-Llama-3.1-8B-Instruct",
            "base_model/Meta-Llama-3.1-8B-Instruct",
            "/base_model/Meta-Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
        ],
        "use_chat_template": True,
        "trust_remote_code": False,
    },
}


# =========================
# 3. Quantization config
# =========================
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
)


# =========================
# 4. Utility functions
# =========================
def resolve_existing_path(path_str: str) -> Optional[str]:
    path = Path(path_str)
    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([
            CWD / path,
            SCRIPT_DIR / path,
        ])

    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())
    return None


def resolve_model_path(cfg: Dict[str, Any]) -> Tuple[str, bool]:
    env_var = cfg.get("env_var")
    env_value = os.environ.get(env_var, "") if env_var else ""

    if env_value:
        resolved = resolve_existing_path(env_value)
        if resolved:
            return resolved, True
        return env_value, False

    for candidate in cfg["candidates"]:
        resolved = resolve_existing_path(candidate)
        if resolved:
            return resolved, True

    # 回退到最后一个 Hugging Face model id
    return cfg["candidates"][-1], False


def resolve_test_file(path_str: str) -> str:
    resolved = resolve_existing_path(path_str)
    if resolved:
        return resolved
    raise FileNotFoundError(
        f"Test file not found: {path_str}. Tried relative to current working directory and script directory."
    )


def count_words(text: str) -> int:
    return len((text or "").split())


def count_days_generated(text: str) -> int:
    days = re.findall(r"\bDAY\s+\d+\b", (text or "").upper())
    return len(set(days))


def parse_duration_from_prompt(prompt: str) -> int:
    m = re.search(r"Duration \(days\):\s*(\d+)", prompt, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return 0


def get_max_new_tokens(prompt: str) -> int:
    days = parse_duration_from_prompt(prompt)
    if days <= 2:
        return 600
    elif days == 3:
        return 800
    elif days == 4:
        return 1000
    else:
        return 1200


def parse_constraints_from_prompt(prompt: str) -> List[str]:
    m = re.search(r"Constraints:\s*(.+)", prompt, flags=re.IGNORECASE)
    if not m:
        return []

    raw = m.group(1).strip()
    raw = raw.replace(" and ", "; ")
    parts = [x.strip() for x in raw.split(";") if x.strip()]

    cleaned = []
    for p in parts:
        low = p.lower()
        if low in {"none", "no constraints"}:
            continue
        cleaned.append(p)

    return cleaned


def check_structure(text: str, required_days: int) -> bool:
    t = (text or "").upper()
    if "DAY 1" not in t:
        return False

    day_count = count_days_generated(text)
    if required_days > 0 and day_count < required_days:
        return False

    if ("TOTAL" not in t) and ("BUDGET" not in t):
        return False

    return True


def check_budget_summary(text: str) -> bool:
    t = (text or "").upper()
    return (
        "TOTAL ESTIMATED BUDGET" in t
        or "TOTAL:" in t
        or "TOTAL COST" in t
        or "REMAINING BUDGET" in t
    )


def check_daily_cost_presence(text: str) -> bool:
    t = (text or "").upper()
    return "ESTIMATED DAILY COST" in t


def constraint_match(constraint: str, output_text: str) -> bool:
    c = constraint.lower()
    out = (output_text or "").lower()

    rules = [
        ("vegetarian", ["vegetarian", "vegan"]),
        ("halal", ["halal"]),
        ("public transport", ["metro", "bus", "subway", "public transport", "train"]),
        ("avoid long walking", ["taxi", "short ride", "minimal walking", "easy walk", "bus", "metro"]),
        ("avoid crowded", ["less crowded", "avoid peak", "off-peak", "quiet", "peaceful"]),
        ("child-friendly", ["child-friendly", "family-friendly", "kids", "children", "panda", "park", "museum"]),
        ("elderly-friendly", ["elderly-friendly", "slow pace", "relax", "easy", "gentle", "minimal walking", "short ride"]),
    ]

    for trigger, keywords in rules:
        if trigger in c:
            return any(k in out for k in keywords)

    return False


def evaluate_constraints(prompt: str, output_text: str) -> Dict[str, Any]:
    constraints = parse_constraints_from_prompt(prompt)

    if not constraints:
        return {
            "has_constraints": False,
            "all_satisfied": True,
            "matched": 0,
            "total": 0,
            "details": {},
        }

    details: Dict[str, bool] = {}
    matched = 0

    for c in constraints:
        ok = constraint_match(c, output_text)
        details[c] = ok
        if ok:
            matched += 1

    return {
        "has_constraints": True,
        "all_satisfied": matched == len(constraints),
        "matched": matched,
        "total": len(constraints),
        "details": details,
    }


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def build_input_text(tokenizer, prompt: str, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt


def trim_generated_text(tokenizer, outputs, input_len: int) -> str:
    generated_ids = outputs[0][input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# =========================
# 5. Model loading / unloading
# =========================
def load_model_bundle(model_key: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    model_name_or_path, is_local = resolve_model_path(cfg)
    trust_remote_code = cfg["trust_remote_code"]

    print(
        f"Loading tokenizer for {cfg['display_name']} from: {model_name_or_path}"
        f" {'(local)' if is_local else '(HF id)'}"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        use_fast=True,
        trust_remote_code=trust_remote_code,
        local_files_only=is_local,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model for {cfg['display_name']}...")

    # 关键：限制 GPU 显存，超出部分 offload 到 CPU / 磁盘
    # 如果还是 OOM，可把 7GiB 改成 6GiB / 5GiB
    max_memory = {
        0: "7GiB",
        "cpu": "40GiB",
    }

    offload_dir = "./offload"
    os.makedirs(offload_dir, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory=max_memory,
        offload_folder=offload_dir,
        offload_state_dict=True,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        local_files_only=is_local,
    )
    model.eval()

    return {
        "model_key": model_key,
        "display_name": cfg["display_name"],
        "resolved_path": model_name_or_path,
        "is_local": is_local,
        "tokenizer": tokenizer,
        "model": model,
    }


def unload_model_bundle(bundle: Dict[str, Any]) -> None:
    model = bundle.get("model")
    tokenizer = bundle.get("tokenizer")

    del model
    del tokenizer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =========================
# 6. Generation
# =========================
def generate(model, tokenizer, prompt: str, model_key: str, cfg: Dict[str, Any]) -> str:
    max_new_tokens = get_max_new_tokens(prompt)
    print(f"[{model_key}] generating... max_new_tokens={max_new_tokens}", flush=True)
    start = time.time()

    input_text = build_input_text(tokenizer, prompt, cfg["use_chat_template"])
    inputs = tokenizer(input_text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
        length_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id,
    )

    if tokenizer.eos_token_id is not None:
        generation_kwargs["eos_token_id"] = tokenizer.eos_token_id

    with torch.no_grad():
        outputs = model.generate(**generation_kwargs)

    text = trim_generated_text(tokenizer, outputs, input_len)

    # 极少数情况下仍残留 prompt，兜底清理
    if text.startswith(prompt):
        text = text[len(prompt):].strip()

    elapsed = time.time() - start
    print(f"[{model_key}] done in {elapsed:.1f}s", flush=True)
    return text.strip()


# =========================
# 7. Evaluation core
# =========================
def evaluate_one_model(
    model_key: str,
    cfg: Dict[str, Any],
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, int]], Dict[int, Dict[str, Any]]]:
    bundle = load_model_bundle(model_key, cfg)
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]

    stats = {
        "structure": 0,
        "budget_summary": 0,
        "daily_cost": 0,
        "days_generated_sum": 0,
        "word_count_sum": 0,
        "constraint_all": 0,
        "constraint_matched": 0,
        "constraint_total": 0,
    }
    constraint_by_type = defaultdict(lambda: {"matched": 0, "total": 0})
    sample_rows: Dict[int, Dict[str, Any]] = {}

    try:
        for i, obj in enumerate(records):
            prompt = obj["prompt"]
            required_days = parse_duration_from_prompt(prompt)
            out = generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                model_key=model_key,
                cfg=cfg,
            )

            structure_ok = check_structure(out, required_days)
            budget_ok = check_budget_summary(out)
            daily_cost_ok = check_daily_cost_presence(out)
            days_generated = count_days_generated(out)
            word_count = count_words(out)
            cons = evaluate_constraints(prompt, out)

            if structure_ok:
                stats["structure"] += 1
            if budget_ok:
                stats["budget_summary"] += 1
            if daily_cost_ok:
                stats["daily_cost"] += 1

            stats["days_generated_sum"] += days_generated
            stats["word_count_sum"] += word_count

            if cons["has_constraints"]:
                stats["constraint_total"] += cons["total"]
                stats["constraint_matched"] += cons["matched"]
                if cons["all_satisfied"]:
                    stats["constraint_all"] += 1

                for k, v in cons["details"].items():
                    constraint_by_type[k]["total"] += 1
                    if v:
                        constraint_by_type[k]["matched"] += 1

            sample_rows[i] = {
                f"{model_key}_structure_ok": structure_ok,
                f"{model_key}_budget_summary_ok": budget_ok,
                f"{model_key}_daily_cost_ok": daily_cost_ok,
                f"{model_key}_days_generated": days_generated,
                f"{model_key}_word_count": word_count,
                f"{model_key}_constraint_has_constraints": cons["has_constraints"],
                f"{model_key}_constraint_all_satisfied": cons["all_satisfied"],
                f"{model_key}_constraint_matched": cons["matched"],
                f"{model_key}_constraint_total": cons["total"],
                f"{model_key}_constraint_details": json.dumps(cons["details"], ensure_ascii=False),
                f"{model_key}_output": out,
            }

            if i < PRINT_FIRST_N:
                print(f"\n[{model_key}] preview sample {i+1}")
                print(out[:800])
                print("-" * 50)

    finally:
        unload_model_bundle(bundle)

    return stats, constraint_by_type, sample_rows


def build_combined_summary(
    records: List[Dict[str, Any]],
    stats_by_model: Dict[str, Dict[str, Any]],
    constraint_by_type_by_model: Dict[str, Dict[str, Dict[str, int]]],
) -> Dict[str, Any]:
    n = len(records)
    constrained_samples = sum(1 for r in records if parse_constraints_from_prompt(r["prompt"]))

    summary: Dict[str, Any] = {
        "samples_evaluated": n,
        "constrained_samples": constrained_samples,
        "structure_correctness": {},
        "budget_summary_presence": {},
        "estimated_daily_cost_presence": {},
        "average_generated_days": {},
        "average_output_length_words": {},
        "constraint_satisfaction_all": {},
        "constraint_match_rate": {},
        "constraint_satisfaction_by_type": {},
    }

    for model_key in MODELS:
        model_stats = stats_by_model[model_key]
        summary["structure_correctness"][f"{model_key}_count"] = model_stats["structure"]
        summary["structure_correctness"][f"{model_key}_rate"] = safe_div(model_stats["structure"], n)

        summary["budget_summary_presence"][f"{model_key}_count"] = model_stats["budget_summary"]

        summary["budget_summary_presence"][f"{model_key}_rate"] = safe_div(model_stats["budget_summary"], n)

        summary["estimated_daily_cost_presence"][f"{model_key}_count"] = model_stats["daily_cost"]
        summary["estimated_daily_cost_presence"][f"{model_key}_rate"] = safe_div(model_stats["daily_cost"], n)

        summary["average_generated_days"][model_key] = safe_div(model_stats["days_generated_sum"], n)
        summary["average_output_length_words"][model_key] = safe_div(model_stats["word_count_sum"], n)

        summary["constraint_satisfaction_all"][f"{model_key}_count"] = model_stats["constraint_all"]
        summary["constraint_satisfaction_all"][f"{model_key}_rate"] = safe_div(
            model_stats["constraint_all"], constrained_samples
        )

        summary["constraint_match_rate"][f"{model_key}_matched"] = model_stats["constraint_matched"]
        summary["constraint_match_rate"][f"{model_key}_total"] = model_stats["constraint_total"]
        summary["constraint_match_rate"][f"{model_key}_rate"] = safe_div(
            model_stats["constraint_matched"], model_stats["constraint_total"]
        )

    all_constraint_keys = sorted(
        set(
            key
            for by_type in constraint_by_type_by_model.values()
            for key in by_type.keys()
        )
    )

    for constraint_key in all_constraint_keys:
        summary["constraint_satisfaction_by_type"][constraint_key] = {}
        for model_key in MODELS:
            matched = constraint_by_type_by_model[model_key][constraint_key]["matched"]
            total = constraint_by_type_by_model[model_key][constraint_key]["total"]
            summary["constraint_satisfaction_by_type"][constraint_key][f"{model_key}_matched"] = matched
            summary["constraint_satisfaction_by_type"][constraint_key][f"{model_key}_total"] = total
            summary["constraint_satisfaction_by_type"][constraint_key][f"{model_key}_rate"] = safe_div(matched, total)

    return summary


def build_detail_rows(
    records: List[Dict[str, Any]],
    per_model_sample_rows: Dict[str, Dict[int, Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    detail_rows: List[Dict[str, Any]] = []

    for i, obj in enumerate(records):
        prompt = obj["prompt"]
        required_days = parse_duration_from_prompt(prompt)
        constraints = parse_constraints_from_prompt(prompt)

        row: Dict[str, Any] = {
            "sample_id": i + 1,
            "required_days": required_days,
            "constraints": "; ".join(constraints),
            "prompt": prompt,
        }

        for model_key in MODELS:
            row.update(per_model_sample_rows[model_key][i])

        detail_rows.append(row)

    return detail_rows


# =========================
# 8. Output
# =========================
def print_summary(summary: Dict[str, Any], stats_by_model: Dict[str, Dict[str, Any]]) -> None:
    n = summary["samples_evaluated"]
    constrained_samples = summary["constrained_samples"]

    print("\n\n========== EXTERNAL MODEL EVALUATION SUMMARY ==========\n")
    print(f"Samples evaluated: {n}")

    print("\n[1] Structure correctness")
    print("Definition: contains all required DAY sections and total/budget summary")
    for model_key, cfg in MODELS.items():
        model_stats = stats_by_model[model_key]
        print(
            f"{cfg['display_name']}: {model_stats['structure']}/{n} = "
            f"{safe_div(model_stats['structure'], n):.2%}"
        )

    print("\n[2] Budget summary presence")
    for model_key, cfg in MODELS.items():
        model_stats = stats_by_model[model_key]
        print(
            f"{cfg['display_name']}: {model_stats['budget_summary']}/{n} = "
            f"{safe_div(model_stats['budget_summary'], n):.2%}"
        )

    print("\n[3] Estimated Daily Cost presence")
    for model_key, cfg in MODELS.items():
        model_stats = stats_by_model[model_key]
        print(
            f"{cfg['display_name']}: {model_stats['daily_cost']}/{n} = "
            f"{safe_div(model_stats['daily_cost'], n):.2%}"
        )

    print("\n[4] Average generated days")
    for model_key, cfg in MODELS.items():
        model_stats = stats_by_model[model_key]
        print(f"{cfg['display_name']}: {safe_div(model_stats['days_generated_sum'], n):.2f}")

    print("\n[5] Average output length (words)")
    for model_key, cfg in MODELS.items():
        model_stats = stats_by_model[model_key]
        print(f"{cfg['display_name']}: {safe_div(model_stats['word_count_sum'], n):.2f}")

    if constrained_samples > 0:
        print("\n[6] Constraint satisfaction (all constraints satisfied per constrained sample)")
        for model_key, cfg in MODELS.items():
            model_stats = stats_by_model[model_key]
            print(
                f"{cfg['display_name']}: {model_stats['constraint_all']}/{constrained_samples} = "
                f"{safe_div(model_stats['constraint_all'], constrained_samples):.2%}"
            )

        print("\n[7] Constraint match rate (matched constraints / total constraints)")
        for model_key, cfg in MODELS.items():
            model_stats = stats_by_model[model_key]
            if model_stats["constraint_total"] > 0:
                print(
                    f"{cfg['display_name']}: {model_stats['constraint_matched']}/{model_stats['constraint_total']} = "
                    f"{safe_div(model_stats['constraint_matched'], model_stats['constraint_total']):.2%}"
                )
            else:
                print(f"{cfg['display_name']}: N/A")

    print("\n=======================================================")


def save_outputs(detail_rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)

    csv_fields = [
        "sample_id",
        "required_days",
        "constraints",
    ]
    for model_key in MODELS:
        csv_fields.extend([
            f"{model_key}_structure_ok",
            f"{model_key}_budget_summary_ok",
            f"{model_key}_daily_cost_ok",
            f"{model_key}_days_generated",
            f"{model_key}_word_count",
            f"{model_key}_constraint_has_constraints",
            f"{model_key}_constraint_all_satisfied",
            f"{model_key}_constraint_matched",
            f"{model_key}_constraint_total",
            f"{model_key}_constraint_details",
        ])

    csv_fields.extend(["prompt"] + [f"{model_key}_output" for model_key in MODELS])

    with open(DETAIL_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in detail_rows:
            writer.writerow(row)

    with open(DETAIL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(detail_rows, f, ensure_ascii=False, indent=2)

    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved files:")
    print(f"- {DETAIL_CSV_PATH}")
    print(f"- {DETAIL_JSON_PATH}")
    print(f"- {SUMMARY_JSON_PATH}")


# =========================
# 9. Main
# =========================
def main() -> None:
    test_file = resolve_test_file(TEST_FILE)
    print(f"Using test file: {test_file}")

    records: List[Dict[str, Any]] = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    if MAX_TEST_SAMPLES is not None:
        records = records[:MAX_TEST_SAMPLES]

    print(f"Loaded test prompts: {len(records)}")

    stats_by_model: Dict[str, Dict[str, Any]] = {}
    constraint_by_type_by_model: Dict[str, Dict[str, Dict[str, int]]] = {}
    per_model_sample_rows: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for model_key, cfg in MODELS.items():
        print("\n" + "=" * 60)
        print(f"START EVALUATING: {cfg['display_name']}")
        print("=" * 60)
        stats, constraint_by_type, sample_rows = evaluate_one_model(model_key, cfg, records)
        stats_by_model[model_key] = stats
        constraint_by_type_by_model[model_key] = constraint_by_type
        per_model_sample_rows[model_key] = sample_rows

    detail_rows = build_detail_rows(records, per_model_sample_rows)
    summary = build_combined_summary(records, stats_by_model, constraint_by_type_by_model)

    print_summary(summary, stats_by_model)
    save_outputs(detail_rows, summary)


if __name__ == "__main__":
    main()