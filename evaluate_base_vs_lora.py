import csv
import json
import os
import re
import time
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# =========================
# 1. Paths / Config
# =========================
BASE_MODEL_DIR = "base_model/travel-lora-qwen2.5-3b"
ADAPTER_DIR = "outputs/travel-lora-qwen2.5-3b-adapter"
TEST_FILE = "travel_dataset_test1_test_pc.jsonl"

# 全量评估设为 None
MAX_TEST_SAMPLES = None

# 打印前几条详细样例（不会影响文件保存）
PRINT_FIRST_N = 120

# 评估结果输出目录
EVAL_OUTPUT_DIR = "eval_outputs"
DETAIL_CSV_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_details.csv")
DETAIL_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_details.json")
SUMMARY_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_summary.json")


# =========================
# 2. Quantization config
# =========================
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
)


# =========================
# 3. Load tokenizer
# =========================
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_DIR,
    use_fast=True,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# =========================
# 4. Load models
# =========================
print("Loading BASE model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True
)
base_model.eval()

print("Loading LoRA model...")
lora_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True
)
lora_model = PeftModel.from_pretrained(
    lora_base,
    ADAPTER_DIR,
    local_files_only=True
)
lora_model.eval()

print("Models loaded.\n")


# =========================
# 5. Utility functions
# =========================
def count_words(text: str) -> int:
    return len((text or "").split())


def count_days_generated(text: str) -> int:
    days = re.findall(r"\bDAY\s+\d+\b", text.upper())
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


def parse_constraints_from_prompt(prompt: str):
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
    """
    结构完整：
    - 至少包含 DAY 1
    - 至少包含要求的天数数目
    - 包含 TOTAL 或 BUDGET 总结
    """
    t = text.upper()

    if "DAY 1" not in t:
        return False

    day_count = count_days_generated(text)
    if required_days > 0 and day_count < required_days:
        return False

    if ("TOTAL" not in t) and ("BUDGET" not in t):
        return False

    return True


def check_budget_summary(text: str) -> bool:
    t = text.upper()
    return (
        "TOTAL ESTIMATED BUDGET" in t
        or "TOTAL:" in t
        or "TOTAL COST" in t
        or "REMAINING BUDGET" in t
    )


def check_daily_cost_presence(text: str) -> bool:
    t = text.upper()
    return "ESTIMATED DAILY COST" in t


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


def evaluate_constraints(prompt: str, output_text: str):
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


def safe_div(a, b):
    return a / b if b else 0.0


def generate(model, prompt: str, model_name: str) -> str:
    max_new_tokens = get_max_new_tokens(prompt)
    print(f"[{model_name}] generating... max_new_tokens={max_new_tokens}", flush=True)
    start = time.time()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            length_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=None
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if text.startswith(prompt):
        text = text[len(prompt):].strip()

    elapsed = time.time() - start
    print(f"[{model_name}] done in {elapsed:.1f}s", flush=True)

    return text.strip()


# =========================
# 6. Load test records
# =========================
records = []

with open(TEST_FILE, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        records.append(obj)

if MAX_TEST_SAMPLES is not None:
    records = records[:MAX_TEST_SAMPLES]

print(f"Loaded test prompts: {len(records)}")


# =========================
# 7. Metric containers
# =========================
base_stats = {
    "structure": 0,
    "budget_summary": 0,
    "daily_cost": 0,
    "days_generated_sum": 0,
    "word_count_sum": 0,
    "constraint_all": 0,
    "constraint_matched": 0,
    "constraint_total": 0,
}

lora_stats = {
    "structure": 0,
    "budget_summary": 0,
    "daily_cost": 0,
    "days_generated_sum": 0,
    "word_count_sum": 0,
    "constraint_all": 0,
    "constraint_matched": 0,
    "constraint_total": 0,
}

base_constraint_by_type = defaultdict(lambda: {"matched": 0, "total": 0})
lora_constraint_by_type = defaultdict(lambda: {"matched": 0, "total": 0})

detail_rows = []


# =========================
# 8. Evaluation loop
# =========================
for i, obj in enumerate(records):
    prompt = obj["prompt"]
    required_days = parse_duration_from_prompt(prompt)
    constraints = parse_constraints_from_prompt(prompt)

    print("\n==============================")
    print(f"TEST CASE {i + 1}/{len(records)}")
    print(f"Required days: {required_days}")

    base_out = generate(base_model, prompt, "BASE")
    lora_out = generate(lora_model, prompt, "LORA")

    # ----- base metrics -----
    base_structure_ok = check_structure(base_out, required_days)
    base_budget_ok = check_budget_summary(base_out)
    base_daily_cost_ok = check_daily_cost_presence(base_out)
    base_days_generated = count_days_generated(base_out)
    base_word_count = count_words(base_out)
    base_cons = evaluate_constraints(prompt, base_out)

    if base_structure_ok:
        base_stats["structure"] += 1
    if base_budget_ok:
        base_stats["budget_summary"] += 1
    if base_daily_cost_ok:
        base_stats["daily_cost"] += 1

    base_stats["days_generated_sum"] += base_days_generated
    base_stats["word_count_sum"] += base_word_count

    if base_cons["has_constraints"]:
        base_stats["constraint_total"] += base_cons["total"]
        base_stats["constraint_matched"] += base_cons["matched"]
        if base_cons["all_satisfied"]:
            base_stats["constraint_all"] += 1

        for k, v in base_cons["details"].items():
            base_constraint_by_type[k]["total"] += 1
            if v:
                base_constraint_by_type[k]["matched"] += 1

    # ----- lora metrics -----
    lora_structure_ok = check_structure(lora_out, required_days)
    lora_budget_ok = check_budget_summary(lora_out)
    lora_daily_cost_ok = check_daily_cost_presence(lora_out)
    lora_days_generated = count_days_generated(lora_out)
    lora_word_count = count_words(lora_out)
    lora_cons = evaluate_constraints(prompt, lora_out)

    if lora_structure_ok:
        lora_stats["structure"] += 1
    if lora_budget_ok:
        lora_stats["budget_summary"] += 1
    if lora_daily_cost_ok:
        lora_stats["daily_cost"] += 1

    lora_stats["days_generated_sum"] += lora_days_generated
    lora_stats["word_count_sum"] += lora_word_count

    if lora_cons["has_constraints"]:
        lora_stats["constraint_total"] += lora_cons["total"]
        lora_stats["constraint_matched"] += lora_cons["matched"]
        if lora_cons["all_satisfied"]:
            lora_stats["constraint_all"] += 1

        for k, v in lora_cons["details"].items():
            lora_constraint_by_type[k]["total"] += 1
            if v:
                lora_constraint_by_type[k]["matched"] += 1

    # 保存每条样本明细
    detail_rows.append({
        "sample_id": i + 1,
        "required_days": required_days,
        "constraints": "; ".join(constraints),

        "base_structure_ok": base_structure_ok,
        "lora_structure_ok": lora_structure_ok,

        "base_budget_summary_ok": base_budget_ok,
        "lora_budget_summary_ok": lora_budget_ok,

        "base_daily_cost_ok": base_daily_cost_ok,
        "lora_daily_cost_ok": lora_daily_cost_ok,

        "base_days_generated": base_days_generated,
        "lora_days_generated": lora_days_generated,

        "base_word_count": base_word_count,
        "lora_word_count": lora_word_count,

        "base_constraint_has_constraints": base_cons["has_constraints"],
        "lora_constraint_has_constraints": lora_cons["has_constraints"],

        "base_constraint_all_satisfied": base_cons["all_satisfied"],
        "lora_constraint_all_satisfied": lora_cons["all_satisfied"],

        "base_constraint_matched": base_cons["matched"],
        "base_constraint_total": base_cons["total"],

        "lora_constraint_matched": lora_cons["matched"],
        "lora_constraint_total": lora_cons["total"],

        "base_constraint_details": json.dumps(base_cons["details"], ensure_ascii=False),
        "lora_constraint_details": json.dumps(lora_cons["details"], ensure_ascii=False),

        "prompt": prompt,
        "base_output": base_out,
        "lora_output": lora_out,
    })

    # 打印前几条样例
    if i < PRINT_FIRST_N:
        print("\nPROMPT:\n")
        print(prompt)

        print("\nBASE OUTPUT:\n")
        print(base_out)

        print("\nLORA OUTPUT:\n")
        print(lora_out)


# =========================
# 9. Build summary
# =========================
n = len(records)
constrained_samples = sum(1 for r in records if parse_constraints_from_prompt(r["prompt"]))

summary = {
    "samples_evaluated": n,
    "constrained_samples": constrained_samples,

    "structure_correctness": {
        "base_count": base_stats["structure"],
        "base_rate": safe_div(base_stats["structure"], n),
        "lora_count": lora_stats["structure"],
        "lora_rate": safe_div(lora_stats["structure"], n),
    },

    "budget_summary_presence": {
        "base_count": base_stats["budget_summary"],
        "base_rate": safe_div(base_stats["budget_summary"], n),
        "lora_count": lora_stats["budget_summary"],
        "lora_rate": safe_div(lora_stats["budget_summary"], n),
    },

    "estimated_daily_cost_presence": {
        "base_count": base_stats["daily_cost"],
        "base_rate": safe_div(base_stats["daily_cost"], n),
        "lora_count": lora_stats["daily_cost"],
        "lora_rate": safe_div(lora_stats["daily_cost"], n),
    },

    "average_generated_days": {
        "base": safe_div(base_stats["days_generated_sum"], n),
        "lora": safe_div(lora_stats["days_generated_sum"], n),
    },

    "average_output_length_words": {
        "base": safe_div(base_stats["word_count_sum"], n),
        "lora": safe_div(lora_stats["word_count_sum"], n),
    },

    "constraint_satisfaction_all": {
        "base_count": base_stats["constraint_all"],
        "base_rate": safe_div(base_stats["constraint_all"], constrained_samples),
        "lora_count": lora_stats["constraint_all"],
        "lora_rate": safe_div(lora_stats["constraint_all"], constrained_samples),
    },

    "constraint_match_rate": {
        "base_matched": base_stats["constraint_matched"],
        "base_total": base_stats["constraint_total"],
        "base_rate": safe_div(base_stats["constraint_matched"], base_stats["constraint_total"]),
        "lora_matched": lora_stats["constraint_matched"],
        "lora_total": lora_stats["constraint_total"],
        "lora_rate": safe_div(lora_stats["constraint_matched"], lora_stats["constraint_total"]),
    },

    "constraint_satisfaction_by_type": {}
}

all_keys = sorted(set(list(base_constraint_by_type.keys()) + list(lora_constraint_by_type.keys())))
for key in all_keys:
    b_total = base_constraint_by_type[key]["total"]
    b_matched = base_constraint_by_type[key]["matched"]
    l_total = lora_constraint_by_type[key]["total"]
    l_matched = lora_constraint_by_type[key]["matched"]

    summary["constraint_satisfaction_by_type"][key] = {
        "base_matched": b_matched,
        "base_total": b_total,
        "base_rate": safe_div(b_matched, b_total),
        "lora_matched": l_matched,
        "lora_total": l_total,
        "lora_rate": safe_div(l_matched, l_total),
    }


# =========================
# 10. Print summary
# =========================
print("\n\n========== EVALUATION SUMMARY ==========\n")
print(f"Samples evaluated: {n}")

print("\n[1] Structure correctness")
print("Definition: contains all required DAY sections and total/budget summary")
print(f"Base: {base_stats['structure']}/{n} = {safe_div(base_stats['structure'], n):.2%}")
print(f"LoRA: {lora_stats['structure']}/{n} = {safe_div(lora_stats['structure'], n):.2%}")

print("\n[2] Budget summary presence")
print(f"Base: {base_stats['budget_summary']}/{n} = {safe_div(base_stats['budget_summary'], n):.2%}")
print(f"LoRA: {lora_stats['budget_summary']}/{n} = {safe_div(lora_stats['budget_summary'], n):.2%}")

print("\n[3] Estimated Daily Cost presence")
print(f"Base: {base_stats['daily_cost']}/{n} = {safe_div(base_stats['daily_cost'], n):.2%}")
print(f"LoRA: {lora_stats['daily_cost']}/{n} = {safe_div(lora_stats['daily_cost'], n):.2%}")

print("\n[4] Average generated days")
print(f"Base: {safe_div(base_stats['days_generated_sum'], n):.2f}")
print(f"LoRA: {safe_div(lora_stats['days_generated_sum'], n):.2f}")

print("\n[5] Average output length (words)")
print(f"Base: {safe_div(base_stats['word_count_sum'], n):.2f}")
print(f"LoRA: {safe_div(lora_stats['word_count_sum'], n):.2f}")

if constrained_samples > 0:
    print("\n[6] Constraint satisfaction (all constraints satisfied per constrained sample)")
    print(f"Base: {base_stats['constraint_all']}/{constrained_samples} = {safe_div(base_stats['constraint_all'], constrained_samples):.2%}")
    print(f"LoRA: {lora_stats['constraint_all']}/{constrained_samples} = {safe_div(lora_stats['constraint_all'], constrained_samples):.2%}")

    print("\n[7] Constraint match rate (matched constraints / total constraints)")
    if base_stats["constraint_total"] > 0:
        print(f"Base: {base_stats['constraint_matched']}/{base_stats['constraint_total']} = {safe_div(base_stats['constraint_matched'], base_stats['constraint_total']):.2%}")
    else:
        print("Base: N/A")

    if lora_stats["constraint_total"] > 0:
        print(f"LoRA: {lora_stats['constraint_matched']}/{lora_stats['constraint_total']} = {safe_div(lora_stats['constraint_matched'], lora_stats['constraint_total']):.2%}")
    else:
        print("LoRA: N/A")

    print("\n[8] Constraint satisfaction by type")
    for key in all_keys:
        b_total = base_constraint_by_type[key]["total"]
        b_matched = base_constraint_by_type[key]["matched"]
        l_total = lora_constraint_by_type[key]["total"]
        l_matched = lora_constraint_by_type[key]["matched"]

        print(f"- {key}")
        print(f"  Base: {b_matched}/{b_total} = {safe_div(b_matched, b_total):.2%}")
        print(f"  LoRA: {l_matched}/{l_total} = {safe_div(l_matched, l_total):.2%}")

print("\n========================================")


# =========================
# 11. Save files
# =========================
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)

# CSV 明细
csv_fields = [
    "sample_id",
    "required_days",
    "constraints",

    "base_structure_ok",
    "lora_structure_ok",

    "base_budget_summary_ok",
    "lora_budget_summary_ok",

    "base_daily_cost_ok",
    "lora_daily_cost_ok",

    "base_days_generated",
    "lora_days_generated",

    "base_word_count",
    "lora_word_count",

    "base_constraint_has_constraints",
    "lora_constraint_has_constraints",

    "base_constraint_all_satisfied",
    "lora_constraint_all_satisfied",

    "base_constraint_matched",
    "base_constraint_total",

    "lora_constraint_matched",
    "lora_constraint_total",

    "base_constraint_details",
    "lora_constraint_details",

    "prompt",
    "base_output",
    "lora_output",
]

with open(DETAIL_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_fields)
    writer.writeheader()
    for row in detail_rows:
        writer.writerow(row)

# JSON 明细
with open(DETAIL_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(detail_rows, f, ensure_ascii=False, indent=2)

# JSON 汇总
with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\nSaved files:")
print(f"- {DETAIL_CSV_PATH}")
print(f"- {DETAIL_JSON_PATH}")
print(f"- {SUMMARY_JSON_PATH}")