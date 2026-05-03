import os
import time
import threading
from datetime import datetime

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    set_seed,
    TrainerCallback,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# =========================
# 0. Progress helpers
# =========================
CURRENT_STAGE = {"name": "init", "start_time": time.time()}
STOP_HEARTBEAT = {"stop": False}


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def set_stage(name: str):
    CURRENT_STAGE["name"] = name
    CURRENT_STAGE["start_time"] = time.time()
    print(f"\n[{now_str()}] ===== STAGE: {name} =====", flush=True)


def heartbeat_worker(interval=20):
    while not STOP_HEARTBEAT["stop"]:
        stage = CURRENT_STAGE["name"]
        elapsed = int(time.time() - CURRENT_STAGE["start_time"])
        print(f"[{now_str()}] ... still in stage [{stage}] | elapsed={elapsed}s", flush=True)
        time.sleep(interval)


class ProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            step = state.global_step
            epoch = state.epoch
            loss = logs.get("loss", None)
            eval_loss = logs.get("eval_loss", None)
            lr = logs.get("learning_rate", None)

            parts = [f"[{now_str()}] TRAIN LOG"]
            parts.append(f"step={step}")
            if epoch is not None:
                parts.append(f"epoch={epoch:.2f}")
            if loss is not None:
                parts.append(f"loss={loss:.4f}")
            if eval_loss is not None:
                parts.append(f"eval_loss={eval_loss:.4f}")
            if lr is not None:
                parts.append(f"lr={lr:.6g}")

            print(" | ".join(parts), flush=True)

    def on_train_begin(self, args, state, control, **kwargs):
        print(f"[{now_str()}] Training started. max_steps={state.max_steps}", flush=True)

    def on_train_end(self, args, state, control, **kwargs):
        print(f"[{now_str()}] Training finished. total_steps={state.global_step}", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % 10 == 0:
            print(
                f"[{now_str()}] step progress: {state.global_step}/{state.max_steps} "
                f"({100 * state.global_step / max(1, state.max_steps):.2f}%)",
                flush=True
            )


# =========================
# 1. Basic config
# =========================
BASE_MODEL_DIR = r"base_model/travel-lora-qwen2.5-3b"
OUTPUT_DIR = r"outputs/travel-lora-qwen2.5-3b-adapter"

TRAIN_FILE = "travel_dataset_test1_train_pc.jsonl"
VAL_FILE = "travel_dataset_test1_val_pc.jsonl"

SEED = 508

# 先做 sanity check；正式训练再改 False
USE_SMALL_SUBSET = False
TRAIN_SUBSET_SIZE = 50
VAL_SUBSET_SIZE = 10


# =========================
# 2. Environment / seed
# =========================
set_stage("environment_setup")
set_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

heartbeat_thread = threading.Thread(
    target=heartbeat_worker,
    kwargs={"interval": 20},
    daemon=True
)
heartbeat_thread.start()

print(f"[{now_str()}] CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"[{now_str()}] GPU: {torch.cuda.get_device_name(0)}", flush=True)
print(f"[{now_str()}] use_bf16={use_bf16}", flush=True)
print(f"[{now_str()}] BASE_MODEL_DIR={BASE_MODEL_DIR}", flush=True)
print(f"[{now_str()}] OUTPUT_DIR={OUTPUT_DIR}", flush=True)

if not os.path.exists(BASE_MODEL_DIR):
    raise FileNotFoundError(f"Base model directory not found: {BASE_MODEL_DIR}")


# =========================
# 3. QLoRA 4-bit config
# =========================
set_stage("build_bnb_config")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
)


# =========================
# 4. Tokenizer / model
# =========================
set_stage("load_tokenizer")
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_DIR,
    use_fast=True,
    local_files_only=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

set_stage("load_model")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)
model.enable_input_require_grads()
model.config.use_cache = False


# =========================
# 5. Load dataset
# =========================
set_stage("load_dataset")
dataset = load_dataset(
    "json",
    data_files={
        "train": TRAIN_FILE,
        "validation": VAL_FILE,
    }
)

if USE_SMALL_SUBSET:
    dataset["train"] = dataset["train"].select(
        range(min(TRAIN_SUBSET_SIZE, len(dataset["train"])))
    )
    dataset["validation"] = dataset["validation"].select(
        range(min(VAL_SUBSET_SIZE, len(dataset["validation"])))
    )

print(
    f"[{now_str()}] dataset loaded | train={len(dataset['train'])} | val={len(dataset['validation'])}",
    flush=True
)

required_cols = {"prompt", "completion"}
for split_name in ["train", "validation"]:
    cols = set(dataset[split_name].column_names)
    missing = required_cols - cols
    if missing:
        raise ValueError(f"{split_name} missing columns: {missing}")


# =========================
# 6. LoRA config
# =========================
set_stage("build_lora_config")
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)


# =========================
# 7. Training config
# =========================
set_stage("build_training_config")
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    do_train=True,
    do_eval=True,

    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,

    learning_rate=2e-4,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",

    logging_steps=1,
    eval_strategy="steps",
    eval_steps=10,
    save_steps=10,
    save_total_limit=2,

    bf16=use_bf16,
    fp16=(torch.cuda.is_available() and not use_bf16),

    completion_only_loss=True,

    report_to="none",
    seed=SEED,
    disable_tqdm=False,
)


# =========================
# 8. Trainer
# =========================
set_stage("build_trainer")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
    peft_config=peft_config,
    callbacks=[ProgressCallback()],
)


# =========================
# 9. Train / save
# =========================
try:
    set_stage("train")
    trainer.train()

    set_stage("save_model")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n[{now_str()}] Training finished. Adapter saved to: {OUTPUT_DIR}", flush=True)
finally:
    STOP_HEARTBEAT["stop"] = True