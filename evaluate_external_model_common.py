import csv
import gc
import json
import os
import re
import time
from collections import defaultdict
from typing import Dict, List, Any, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


# =========================
# 1. Shared config
# =========================
TEST_FILE = "travel_dataset_test1_test_pc.jsonl"
MAX_TEST_SAMPLES = None
PRINT_FIRST_N = 10
DEFAULT_OUTPUT_DIR = "./eval_outputs_external"


# =========================
# 2. Basic utilities
# =========================
def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def count_words(text: str) -> int:
    return len((text or "").split())


def count_days_generated(text: str) -> int:
    days = re.findall(r"\bDAY\s+\d+\b", (text or "").upper())
    return len(set(days))


def parse_duration_from_prompt(prompt: str) -> int:
    m = re.search(r"Duration \(days\):\s*(\d+)", prompt or "", flags=re.IGNORECASE)
    return int(m.group(1)) if m else 0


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
    m = re.search(r"Constraints:\s*(.+)", prompt or "", flags=re.IGNORECASE)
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
    return "ESTIMATED DAILY COST" in (text or "").upper()


def constraint_match(constraint: str, output_text: str) -> bool:
    c = constraint.lower()
    out = output_text.lower()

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
            "details": {}
        }

    details = {}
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
        "details": details
    }


# =========================
# 3. Dataset loading
# =========================
def load_test_records(test_file: str = TEST_FILE, max_test_samples: Optional[int] = MAX_TEST_SAMPLES) -> List[Dict[str, Any]]:
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test file not found: {test_file}")

    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt = obj["prompt"]
            completion = obj.get("completion", "")
            records.append({
                "prompt": prompt,
                "completion": completion,
            })

    if max_test_samples is not None:
        records = records[:max_test_samples]

    print(f"Loaded test prompts: {len(records)}")
    return records


# =========================
# 4. Model / tokenizer loading
# =========================
def build_bnb_config() -> BitsAndBytesConfig:
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )


def load_model_and_tokenizer(
    model_path: str,
    trust_remote_code: bool = True,
    local_files_only: bool = True,
    gpu_limit: str = "6GiB",
    cpu_limit: str = "40GiB",
    offload_folder: str = "./offload_tmp",
    quant_mode: str = "4bit",   # "4bit" or "8bit_cpu_offload"
) -> Tuple[Any, Any]:
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    os.makedirs(offload_folder, exist_ok=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    if quant_mode == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map="auto",
            max_memory={0: gpu_limit, "cpu": cpu_limit},
            offload_folder=offload_folder,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

    elif quant_mode == "8bit_cpu_offload":
        quant_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )

        # 关键：显式告诉 transformers 允许部分模块放 CPU
        device_map = "auto"

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map=device_map,
            max_memory={0: gpu_limit, "cpu": cpu_limit},
            offload_folder=offload_folder,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    model.eval()
    return model, tokenizer


# =========================
# 5. Prompt formatting
# =========================
def build_model_input(model_name: str, tokenizer, raw_prompt: str) -> str:
    # 为了与 evaluate_base_vs_lora.py 严格对齐，
    # 所有 external models 主实验统一直接使用原始 prompt
    return raw_prompt


# =========================
# 6. Generation
# =========================
def generate_text(model, tokenizer, prompt: str, model_name: str) -> str:
    max_new_tokens = get_max_new_tokens(prompt)
    print(f"[{model_name}] generating... max_new_tokens={max_new_tokens}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            length_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=None,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if decoded.startswith(prompt):
        decoded = decoded[len(prompt):].strip()

    return decoded.strip()


# =========================
# 7. Evaluation core
# =========================
def init_stats() -> Dict[str, float]:
    return {
        "structure": 0,
        "budget_summary": 0,
        "daily_cost": 0,
        "days_generated_sum": 0,
        "word_count_sum": 0,
        "constraint_all": 0,
        "constraint_matched": 0,
        "constraint_total": 0,
    }


def evaluate_single_model(
    model,
    tokenizer,
    model_name: str,
    test_file: str = TEST_FILE,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    print_first_n: int = PRINT_FIRST_N,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    records = load_test_records(test_file=test_file)

    stats = init_stats()
    constraint_by_type = defaultdict(lambda: {"matched": 0, "total": 0})
    detail_rows = []

    start_all = time.time()

    for i, row in enumerate(records):
        prompt = row["prompt"]
        required_days = parse_duration_from_prompt(prompt)
        constraints = parse_constraints_from_prompt(prompt)

        print("\n" + "=" * 30)
        print(f"TEST CASE {i + 1}/{len(records)}")
        print(f"Required days: {required_days}")

        model_input = build_model_input(model_name, tokenizer, prompt)

        t0 = time.time()
        out = generate_text(model, tokenizer, model_input, model_name)
        elapsed = time.time() - t0
        print(f"[{model_name}] done in {elapsed:.1f}s")

        structure_ok = check_structure(out, required_days)
        budget_summary_ok = check_budget_summary(out)
        daily_cost_ok = check_daily_cost_presence(out)
        days_generated = count_days_generated(out)
        word_count = count_words(out)
        constraint_eval = evaluate_constraints(prompt, out)

        if structure_ok:
            stats["structure"] += 1
        if budget_summary_ok:
            stats["budget_summary"] += 1
        if daily_cost_ok:
            stats["daily_cost"] += 1

        stats["days_generated_sum"] += days_generated
        stats["word_count_sum"] += word_count

        if constraint_eval["has_constraints"]:
            if constraint_eval["all_satisfied"]:
                stats["constraint_all"] += 1
            stats["constraint_matched"] += constraint_eval["matched"]
            stats["constraint_total"] += constraint_eval["total"]

            for k, ok in constraint_eval["details"].items():
                constraint_by_type[k]["total"] += 1
                if ok:
                    constraint_by_type[k]["matched"] += 1

        detail_rows.append({
            "sample_id": i + 1,
            "required_days": required_days,
            "constraints": "; ".join(constraints),

            "structure_ok": structure_ok,
            "budget_summary_ok": budget_summary_ok,
            "daily_cost_ok": daily_cost_ok,

            "days_generated": days_generated,
            "word_count": word_count,

            "constraint_has_constraints": constraint_eval["has_constraints"],
            "constraint_all_satisfied": constraint_eval["all_satisfied"],
            "constraint_matched": constraint_eval["matched"],
            "constraint_total": constraint_eval["total"],
            "constraint_details": json.dumps(constraint_eval["details"], ensure_ascii=False),

            "prompt": prompt,
            "model_output": out,
        })

        if i < print_first_n:
            print("\nPROMPT:\n")
            print(prompt)
            print("\nOUTPUT:\n")
            print(out)

    n = len(records)
    constrained_samples = sum(1 for r in records if parse_constraints_from_prompt(r["prompt"]))

    summary = {
        "model_name": model_name,
        "samples_evaluated": n,
        "constrained_samples": constrained_samples,

        "structure_correctness": {
            "count": stats["structure"],
            "rate": safe_div(stats["structure"], n),
        },

        "budget_summary_presence": {
            "count": stats["budget_summary"],
            "rate": safe_div(stats["budget_summary"], n),
        },

        "estimated_daily_cost_presence": {
            "count": stats["daily_cost"],
            "rate": safe_div(stats["daily_cost"], n),
        },

        "average_generated_days": safe_div(stats["days_generated_sum"], n),
        "average_output_length_words": safe_div(stats["word_count_sum"], n),

        "constraint_satisfaction_all": {
            "count": stats["constraint_all"],
            "rate": safe_div(stats["constraint_all"], constrained_samples),
        },

        "constraint_match_rate": {
            "matched": stats["constraint_matched"],
            "total": stats["constraint_total"],
            "rate": safe_div(stats["constraint_matched"], stats["constraint_total"]),
        },

        "constraint_satisfaction_by_type": {
            k: {
                "matched": v["matched"],
                "total": v["total"],
                "rate": safe_div(v["matched"], v["total"]),
            }
            for k, v in sorted(constraint_by_type.items())
        },

        "elapsed_seconds_total": round(time.time() - start_all, 2),
    }

    base_name = safe_name(model_name)
    detail_csv_path = os.path.join(output_dir, f"{base_name}_details.csv")
    detail_json_path = os.path.join(output_dir, f"{base_name}_details.json")
    summary_json_path = os.path.join(output_dir, f"{base_name}_summary.json")

    csv_fields = list(detail_rows[0].keys()) if detail_rows else []
    if csv_fields:
        with open(detail_csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(detail_rows)

    with open(detail_json_path, "w", encoding="utf-8") as f:
        json.dump(detail_rows, f, ensure_ascii=False, indent=2)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n=== {model_name} Summary ===")
    print(f"Structure Correctness: {stats['structure']}/{n} = {safe_div(stats['structure'], n):.2%}")
    print(f"Budget Summary Presence: {stats['budget_summary']}/{n} = {safe_div(stats['budget_summary'], n):.2%}")
    print(f"Daily Cost Presence: {stats['daily_cost']}/{n} = {safe_div(stats['daily_cost'], n):.2%}")
    print(f"Avg Generated Days: {safe_div(stats['days_generated_sum'], n):.2f}")
    print(f"Avg Output Length: {safe_div(stats['word_count_sum'], n):.2f} words")
    if constrained_samples > 0:
        print(f"Constraint All Satisfied: {stats['constraint_all']}/{constrained_samples} = {safe_div(stats['constraint_all'], constrained_samples):.2%}")
        print(f"Constraint Match Rate: {stats['constraint_matched']}/{stats['constraint_total']} = {safe_div(stats['constraint_matched'], stats['constraint_total']):.2%}")

    print("\nSaved files:")
    print(f"- {detail_csv_path}")
    print(f"- {detail_json_path}")
    print(f"- {summary_json_path}")

    return summary


# =========================
# 8. Cleanup helper
# =========================
def cleanup_model(model=None, tokenizer=None):
    try:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass