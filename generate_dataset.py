# generate_dataset.py
import argparse
import json
import time

from scenario_sampler import sample_scenario
from quality_gate import is_valid_itinerary, Deduper

# Import your existing function
from main import plan_trip

def build_instruction_and_input(scn: dict):
    """
    Recommended: instruction fixed, context goes into input.
    This helps generalization.
    """
    instruction = "Plan a personalized travel itinerary."
    input_text = (
        f"Destination: {scn['city']}, {scn['country']}\n"
        f"Start Date: {scn['start_date']}\n"
        f"Duration (days): {scn['days']}\n"
        f"Budget: {scn['budget']} ({scn['home_currency']})\n"
        f"Requirements: {scn['requirements']}\n"
    )
    return instruction, input_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--out", type=str, default="travel_dataset.jsonl")
    parser.add_argument("--sleep", type=float, default=0.2, help="sleep seconds between teacher calls")
    args = parser.parse_args()

    deduper = Deduper()

    ok_count = 0
    bad_count = 0

    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(args.n):
            scn = sample_scenario()
            instruction, input_text = build_instruction_and_input(scn)

            # Call your planner in quiet + return_data mode
            result = plan_trip(
                scn["city"], scn["country"], scn["home_currency"],
                scn["budget"], scn["days"], scn["start_date"], scn["requirements"],
                return_data=True,
                quiet=True
            )

            if not result or "output" not in result:
                bad_count += 1
                print(f"[{i+1}/{args.n}] ❌ teacher_failed")
                time.sleep(args.sleep)
                continue

            output = result["output"]

            valid, reason = is_valid_itinerary(output)
            if not valid:
                bad_count += 1
                print(f"[{i+1}/{args.n}] ❌ rejected: {reason}")
                time.sleep(args.sleep)
                continue

            if deduper.is_duplicate(instruction, input_text, output):
                bad_count += 1
                print(f"[{i+1}/{args.n}] ❌ rejected: duplicate")
                time.sleep(args.sleep)
                continue

            record = {
                "instruction": instruction,
                "input": input_text,
                "output": output,
                "meta": scn.get("meta", {})
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ok_count += 1
            print(f"[{i+1}/{args.n}] ✅ saved (ok={ok_count}, bad={bad_count})")

            time.sleep(args.sleep)

    print("\nDONE.")
    print(f"Output file: {args.out}")
    print(f"Saved: {ok_count}, Rejected: {bad_count}")

if __name__ == "__main__":
    main()