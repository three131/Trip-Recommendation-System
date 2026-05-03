import csv
import json
import os
import re
import time
from collections import defaultdict
from typing import Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


# =========================
# 1. Paths / Config
# =========================
TEST_FILE = os.environ.get("TEST_FILE", "travel_dataset_test1_test_pc.jsonl")

# 全量评估设为 None
MAX_TEST_SAMPLES = None

# 打印前几条详细样例（不会影响文件保存）
PRINT_FIRST_N = 120

# 评估结果输出目录
EVAL_OUTPUT_DIR = os.environ.get("EVAL_OUTPUT_DIR", "./eval_outputs")
DETAIL_CSV_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_details.csv")
DETAIL_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_details.json")
SUMMARY_JSON_PATH = os.path.join(EVAL_OUTPUT_DIR, "evaluation_external_summary.json")

# 外部模型：支持直接填 Hugging Face model id，也支持填本地目录
# 如果你已经提前下载到本地，可以通过环境变量覆盖：
#   QWEN7B_MODEL_DIR=/path/to/model
#   LLAMA8B_MODEL_DIR=/path/to/model
MODELS = {
    "qwen2_5_7b": {
        "display_name": "Qwen2.5-7B-Instruct",
        "model_name_or_path": os.environ.get("QWEN7B_MODEL_DIR", "Qwen/Qwen2.5-7B-Instruct"),
        "use_chat_template": False,
        "trust_remote_code": True,
    },
    "llama3_1_8b": {
        "display_name": "Llama-3.1-8B-Instruct",
        "model_name_or_path": os.environ.get("LLAMA8B_MODEL_DIR", "meta-llama/Llama-3.1-8B-Instruct"),
        "use_chat_template": True,
        "trust_remote_code": False,
    },
}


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
# 3. Utility functions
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



def build_model_input(tokenizer, prompt: str, use_chat_template: bool):
    if use_chat_template:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    return tokenizer(prompt, return_tensors="pt")



def trim_generated_text(tokenizer, outputs, input_len: int) -> str:
    generated_ids = outputs[0][input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()



def load_model_bundle(cfg: Dict[str, Any]) -> Dict[str, Any]:
    model_name_or_path = cfg["model_name_or_path"]
    trust_remote_code = cfg["trust_remote_code"]

    print(f"Loading tokenizer for {cfg['display_name']} from: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model for {cfg['display_name']}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    model.eval()

    return {
        "tokenizer": tokenizer,
        "model": model,
    }



def generate(model, tokenizer, prompt: str, model_key: str, cfg: Dict[str, Any]) -> str:
    max_new_tokens = get_max_new_tokens(prompt)
    print(f"[{model_key}] generating... max_new_tokens={max_new_tokens}", flush=True)
    start = time.time()

    inputs = build_model_input(tokenizer, prompt, cfg["use_chat_template"])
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

    # 兼容少数模型返回里仍带有原 prompt 的情况
    if text.startswith(prompt):
        text = text[len(prompt):].strip()

    elapsed = time.time() - start
    print(f"[{model_key}] done in {elapsed:.1f}s", flush=True)

    return text.strip()


# =========================
# 4. Load models
# =========================
loaded_models: Dict[str, Dict[str, Any]] = {}
for key, cfg in MODELS.items():
    loaded_models[key] = load_model_bundle(cfg)

print("All external models loaded.\n")


# =========================
# 5. Load test records
# =========================
records: List[Dict[str, Any]] = []

with open(TEST_FILE, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        records.append(obj)

if MAX_TEST_SAMPLES is not None:
    records = records[:MAX_TEST_SAMPLES]

print(f"Loaded test prompts: {len(records)}")


# =========================
# 6. Metric containers
# =========================
stats_by_model = {}
constraint_by_type_by_model = {}
for model_key in MODELS:
    stats_by_model[model_key] = {
        "structure": 0,
        "budget_summary": 0,
        "daily_cost": 0,
        "days_generated_sum": 0,
        "word_count_sum": 0,
        "constraint_all": 0,
        "constraint_matched": 0,
        "constraint_total": 0,
    }
    constraint_by_type_by_model[model_key] = defaultdict(lambda: {"matched": 0, "total": 0})

detail_rows = []


# =========================
# 7. Evaluation loop
# =========================
for i, obj in enumerate(records):
    prompt = obj["prompt"]
    required_days = parse_duration_from_prompt(prompt)
    constraints = parse_constraints_from_prompt(prompt)

    print("\n==============================")
    print(f"TEST CASE {i + 1}/{len(records)}")
    print(f"Required days: {required_days}")

    row = {
        "sample_id": i + 1,
        "required_days": required_days,
        "constraints": "; ".join(constraints),
        "prompt": prompt,
    }

    generated_outputs = {}

    for model_key, cfg in MODELS.items():
        model_bundle = loaded_models[model_key]
        out = generate(
            model=model_bundle["model"],
            tokenizer=model_bundle["tokenizer"],
            prompt=prompt,
            model_key=model_key,
            cfg=cfg,
        )
        generated_outputs[model_key] = out

        structure_ok = check_structure(out, required_days)
        budget_ok = check_budget_summary(out)
        daily_cost_ok = check_daily_cost_presence(out)
        days_generated = count_days_generated(out)
        word_count = count_words(out)
        cons = evaluate_constraints(prompt, out)

        model_stats = stats_by_model[model_key]
        if structure_ok:
            model_stats["structure"] += 1
        if budget_ok:
            model_stats["budget_summary"] += 1
        if daily_cost_ok:
            model_stats["daily_cost"] += 1

        model_stats["days_generated_sum"] += days_generated
        model_stats["word_count_sum"] += word_count

        if cons["has_constraints"]:
            model_stats["constraint_total"] += cons["total"]
            model_stats["constraint_matched"] += cons["matched"]
            if cons["all_satisfied"]:
                model_stats["constraint_all"] += 1

            for k, v in cons["details"].items():
                constraint_by_type_by_model[model_key][k]["total"] += 1
                if v:
                    constraint_by_type_by_model[model_key][k]["matched"] += 1

        row[f"{model_key}_structure_ok"] = structure_ok
        row[f"{model_key}_budget_summary_ok"] = budget_ok
        row[f"{model_key}_daily_cost_ok"] = daily_cost_ok
        row[f"{model_key}_days_generated"] = days_generated
        row[f"{model_key}_word_count"] = word_count
        row[f"{model_key}_constraint_has_constraints"] = cons["has_constraints"]
        row[f"{model_key}_constraint_all_satisfied"] = cons["all_satisfied"]
        row[f"{model_key}_constraint_matched"] = cons["matched"]
        row[f"{model_key}_constraint_total"] = cons["total"]
        row[f"{model_key}_constraint_details"] = json.dumps(cons["details"], ensure_ascii=False)
        row[f"{model_key}_output"] = out

    detail_rows.append(row)

    if i < PRINT_FIRST_N:
        print("\nPROMPT:\n")
        print(prompt)
        for model_key, out in generated_outputs.items():
            print(f"\n{MODELS[model_key]['display_name'].upper()} OUTPUT:\n")
            print(out)


# =========================
# 8. Build summary
# =========================
n = len(records)
constrained_samples = sum(1 for r in records if parse_constraints_from_prompt(r["prompt"]))

summary = {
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
    summary["constraint_satisfaction_all"][f"{model_key}_rate"] = safe_div(model_stats["constraint_all"], constrained_samples)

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


# =========================
# 9. Print summary
# =========================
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

    print("\n[8] Constraint satisfaction by type")
    for constraint_key in all_constraint_keys:
        print(f"- {constraint_key}")
        for model_key, cfg in MODELS.items():
            matched = constraint_by_type_by_model[model_key][constraint_key]["matched"]
            total = constraint_by_type_by_model[model_key][constraint_key]["total"]
            print(
                f"  {cfg['display_name']}: {matched}/{total} = {safe_div(matched, total):.2%}"
            )

print("\n=======================================================")


# =========================
# 10. Save files
# =========================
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
