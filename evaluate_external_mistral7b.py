from evaluate_external_model_common import (
    load_model_and_tokenizer,
    evaluate_single_model,
    cleanup_model,
)

MODEL_NAME = "Mistral-7B-Instruct-v0.3"
MODEL_PATH = r"./base_model/Mistral-7B-Instruct-v0.3"
TEST_FILE = "travel_dataset_test1_test_pc.jsonl"
OUTPUT_DIR = "./eval_outputs_external"


def main():
    model = None
    tokenizer = None

    try:
        print(f"\n{'=' * 60}")
        print(f"Evaluating {MODEL_NAME}")
        print(f"{'=' * 60}\n")

        model, tokenizer = load_model_and_tokenizer(
            model_path=MODEL_PATH,
            trust_remote_code=False,
            local_files_only=True,
            gpu_limit="6GiB",
            cpu_limit="40GiB",
            offload_folder="./offload_mistral7b",
            quant_mode="4bit",
        )

        evaluate_single_model(
            model=model,
            tokenizer=tokenizer,
            model_name=MODEL_NAME,
            test_file=TEST_FILE,
            output_dir=OUTPUT_DIR,
            print_first_n=10,
        )

    finally:
        cleanup_model(model, tokenizer)


if __name__ == "__main__":
    main()