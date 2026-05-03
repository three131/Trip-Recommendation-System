import json
import random
import re
from pathlib import Path
from collections import defaultdict, Counter

INPUT_FILE = "travel_dataset_test1.jsonl"
SEED = 508
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1


def parse_city_from_input(input_text: str) -> str:
    m = re.search(r"Destination:\s*([^,\n]+)", input_text or "")
    return m.group(1).strip().lower() if m else "unknown_city"


def get_constraint_bucket(meta: dict) -> str:
    constraints = (meta or {}).get("constraints", []) or []
    n = len(constraints)
    if n == 0:
        return "none"
    if n == 1:
        return "one"
    return "multi"


def build_stratum_key(obj: dict) -> str:
    meta = obj.get("meta", {}) or {}
    city = parse_city_from_input(obj.get("input", ""))
    interest = str(meta.get("interest", "unknown_interest")).lower()
    constraint_bucket = get_constraint_bucket(meta)
    # 用 city + interest + constraint_bucket，避免分层过细导致大量单条 strata
    return f"{city}__{interest}__{constraint_bucket}"


def safe_split_group(items, rng):
    items = list(items)
    rng.shuffle(items)
    n = len(items)

    if n == 1:
        return items, [], []
    if n == 2:
        return [items[0]], [items[1]], []
    if n == 3:
        return [items[0]], [items[1]], [items[2]]

    n_train = max(1, int(round(n * TRAIN_RATIO)))
    n_val = max(1, int(round(n * VAL_RATIO)))
    n_test = n - n_train - n_val

    if n_test <= 0:
        n_test = 1
        if n_train > 1:
            n_train -= 1
        else:
            n_val = max(0, n_val - 1)

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]
    return train_items, val_items, test_items


def to_prompt_completion(obj: dict) -> dict:
    instruction = (obj.get("instruction") or "").strip()
    input_text = (obj.get("input") or "").strip()
    output_text = (obj.get("output") or "").strip()

    prompt = instruction if not input_text else f"{instruction}\n\n{input_text}"
    return {
        "prompt": prompt,
        "completion": output_text,
    }


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(name: str, rows):
    city_counter = Counter()
    interest_counter = Counter()
    bucket_counter = Counter()
    for obj in rows:
        city_counter[parse_city_from_input(obj.get("input", ""))] += 1
        meta = obj.get("meta", {}) or {}
        interest_counter[str(meta.get("interest", "unknown_interest")).lower()] += 1
        bucket_counter[get_constraint_bucket(meta)] += 1

    print(f"\n{name} size: {len(rows)}")
    print(" city:", dict(sorted(city_counter.items())))
    print(" interest:", dict(sorted(interest_counter.items())))
    print(" constraint_bucket:", dict(sorted(bucket_counter.items())))


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    rng = random.Random(SEED)

    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Skip bad JSON at line {line_idx}: {e}")

    print(f"Loaded {len(records)} records")

    groups = defaultdict(list)
    for obj in records:
        groups[build_stratum_key(obj)].append(obj)

    print(f"Number of strata: {len(groups)}")

    train_rows, val_rows, test_rows = [], [], []
    for _, items in groups.items():
        tr, va, te = safe_split_group(items, rng)
        train_rows.extend(tr)
        val_rows.extend(va)
        test_rows.extend(te)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    stem = input_path.stem
    train_path = input_path.with_name(f"{stem}_train.jsonl")
    val_path = input_path.with_name(f"{stem}_val.jsonl")
    test_path = input_path.with_name(f"{stem}_test.jsonl")

    train_pc_path = input_path.with_name(f"{stem}_train_pc.jsonl")
    val_pc_path = input_path.with_name(f"{stem}_val_pc.jsonl")
    test_pc_path = input_path.with_name(f"{stem}_test_pc.jsonl")

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(test_path, test_rows)

    write_jsonl(train_pc_path, [to_prompt_completion(x) for x in train_rows])
    write_jsonl(val_pc_path, [to_prompt_completion(x) for x in val_rows])
    write_jsonl(test_pc_path, [to_prompt_completion(x) for x in test_rows])

    print("\nDone.")
    print(f"Train raw: {len(train_rows)} -> {train_path}")
    print(f"Val raw:   {len(val_rows)} -> {val_path}")
    print(f"Test raw:  {len(test_rows)} -> {test_path}")
    print(f"Train pc:  {len(train_rows)} -> {train_pc_path}")
    print(f"Val pc:    {len(val_rows)} -> {val_pc_path}")
    print(f"Test pc:   {len(test_rows)} -> {test_pc_path}")

    summarize("Train", train_rows)
    summarize("Val", val_rows)
    summarize("Test", test_rows)


if __name__ == "__main__":
    main()
