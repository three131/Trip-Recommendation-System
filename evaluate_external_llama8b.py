from evaluate_external_model_common import (
    load_model_and_tokenizer,
    evaluate_single_model,
    cleanup_model,
)

MODEL_NAME = "Llama-3.1-8B-Instruct"
MODEL_PATH = r"./base_model/Meta-Llama-3.1-8B-Instruct"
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
            trust_remote_code=True,
            local_files_only=True,
            gpu_limit="5GiB",
            cpu_limit="48GiB",
            offload_folder="./offload_llama8b",
            quant_mode="8bit_cpu_offload",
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