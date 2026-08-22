import os
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("greedy", "true")
os.environ.setdefault("temperature", "0.0")
os.environ.setdefault("top_p", "1.0")
os.environ.setdefault("top_k", "0")
os.environ.setdefault("repetition_penalty", "1.0")
os.environ.setdefault("presence_penalty", "0.0")
os.environ.setdefault("out_seq_length", "4096")

import qa_utils as utils


DEFAULT_MODEL_PATH = "models/Qwen3-VL-8B-Thinking/"
GENERATION_CONFIG = {
    "do_sample": os.environ.get("greedy", "true").lower() not in {"1", "true", "yes"},
    "temperature": float(os.environ.get("temperature", "0.0")),
    "top_p": float(os.environ.get("top_p", "1.0")),
    "top_k": int(os.environ.get("top_k", "0")),
    "repetition_penalty": float(os.environ.get("repetition_penalty", "1.1")),
}
STOP_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run local Qwen3-VL-8B-Thinking tests.")
    parser.add_argument("--model-path")
    parser.add_argument("--model-id", dest="model_path", help="Alias for --model-path.")
    parser.add_argument("--model", dest="model_path", help="Alias for --model-path.")
    parser.add_argument("--model-label")
    parser.add_argument(
        "--questions-file",
        help="Single question JSON containing both open-ended and TF question fields.",
    )
    parser.add_argument(
        "--sampled-questions",
        help="Alias for --questions-file, kept for old sampled-question commands.",
    )
    parser.add_argument("--open-ended-questions", default=str(utils.DEFAULT_OPEN_ENDED_FILE))
    parser.add_argument("--tf-questions", default=str(utils.DEFAULT_TF_FILE))
    parser.add_argument("--open-ended-prompt", default=str(utils.DEFAULT_OPEN_ENDED_PROMPT))
    parser.add_argument("--tf-prompt", default=str(utils.DEFAULT_TF_PROMPT))
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument("--folder", nargs="*", help="Only test these folder names.")
    parser.add_argument("--image", help="Only test one image filename.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("batch_size", "4")),
        help="Number of independent image-question prompts to generate together.",
    )
    parser.add_argument(
        "--progress-file",
        help="Append one JSONL record per completed question. Defaults to OUTPUT.json.progress.jsonl.",
    )
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("open_ended", "tf"),
        default=("open_ended", "tf"),
        help="Question groups to run.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("out_seq_length", "4096")))
    parser.add_argument("--greedy", default=os.environ.get("greedy", "true"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("temperature", "0.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("top_p", "1.0")))
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("top_k", "0")))
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=float(os.environ.get("repetition_penalty", "1.0")),
    )
    return parser.parse_args()


def split_thinking_response(text):
    if text is None:
        return "", ""

    text = text.strip()
    for token in STOP_TOKENS:
        if token in text:
            text = text.split(token, 1)[0].strip()

    reasoning = ""
    if "</think>" in text:
        before, text = text.split("</think>", 1)
        reasoning = before.replace("<think>", "").strip()
        text = text.strip()
    elif "<think>" in text:
        return "", text.replace("<think>", "").strip()

    for token in STOP_TOKENS:
        text = text.replace(token, "")

    answer = text.replace("<think>", "").replace("</think>", "").strip()
    return answer, reasoning


def clean_thinking_response(text):
    answer, _ = split_thinking_response(text)
    return answer


def build_messages(prompt, image_path):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": ""}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def ask_batch_model(model, processor, jobs, max_new_tokens):
    messages = [
        build_messages(job["prompt"], job["image_path"])
        for job in jobs
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)
    input_length = inputs.input_ids.shape[1]

    import torch

    with torch.inference_mode(), reuse_same_image_features(model, inputs, jobs) as reused_image_features:
        if reused_image_features:
            print("Reusing visual encoding for same-image batch.", flush=True)
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **GENERATION_CONFIG,
        )
    generated_ids_trimmed = generated_ids[:, input_length:]
    output_texts = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return [split_thinking_response(text) for text in output_texts]


@contextmanager
def reuse_same_image_features(model, inputs, jobs):
    if len(jobs) < 2:
        yield False
        return
    if len({job["relative_image_path"] for job in jobs if "relative_image_path" in job}) != 1:
        yield False
        return
    if "pixel_values" not in inputs or "image_grid_thw" not in inputs:
        yield False
        return

    import torch

    image_grid_thw = inputs["image_grid_thw"]
    pixel_values = inputs["pixel_values"]
    if image_grid_thw is None or pixel_values is None or image_grid_thw.shape[0] != len(jobs):
        yield False
        return
    if not torch.equal(image_grid_thw, image_grid_thw[:1].expand_as(image_grid_thw)):
        yield False
        return

    inner_model = getattr(model, "model", None)
    original_get_image_features = getattr(inner_model, "get_image_features", None)
    if original_get_image_features is None:
        yield False
        return

    cached_features = {}

    def cached_get_image_features(pixel_values_arg, image_grid_thw_arg=None):
        if (
            image_grid_thw_arg is None
            or image_grid_thw_arg.shape[0] != len(jobs)
            or not torch.equal(image_grid_thw_arg, image_grid_thw_arg[:1].expand_as(image_grid_thw_arg))
        ):
            return original_get_image_features(pixel_values_arg, image_grid_thw_arg)

        if "image_embed" not in cached_features:
            first_pixel_count = int(image_grid_thw_arg[0].prod().item())
            image_embeds, deepstack_image_embeds = original_get_image_features(
                pixel_values_arg[:first_pixel_count],
                image_grid_thw_arg[:1],
            )
            cached_features["image_embed"] = image_embeds[0]
            cached_features["deepstack_image_embeds"] = deepstack_image_embeds

        image_embed = cached_features["image_embed"]
        deepstack_image_embeds = cached_features["deepstack_image_embeds"]
        batch_size = image_grid_thw_arg.shape[0]
        return (
            tuple(image_embed for _ in range(batch_size)),
            [
                feature.repeat((batch_size,) + (1,) * (feature.dim() - 1))
                for feature in deepstack_image_embeds
            ],
        )

    inner_model.get_image_features = cached_get_image_features
    try:
        yield True
    finally:
        inner_model.get_image_features = original_get_image_features


def ask_model(model, processor, prompt, image_path, max_new_tokens):
    return ask_batch_model(
        model,
        processor,
        [{"prompt": prompt, "image_path": image_path}],
        max_new_tokens,
    )[0]


def batched_by_image(jobs, batch_size):
    batch_size = max(1, batch_size)
    batch = []
    current_image = None

    for job in jobs:
        image_key = job["relative_image_path"]
        if batch and (image_key != current_image or len(batch) >= batch_size):
            yield batch
            batch = []
        batch.append(job)
        current_image = image_key

    if batch:
        yield batch


def resolve_progress_path(output_path, progress_file):
    if progress_file:
        progress_path = Path(progress_file)
        if not progress_path.is_absolute():
            progress_path = utils.resolve_path(progress_path, utils.OUTPUT_DIR)
        return progress_path
    return output_path.with_suffix(output_path.suffix + ".progress.jsonl")


def append_progress(progress_path, job, answer, error, reasoning):
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "image_path": job["relative_image_path"],
        "question_field": job["question_field"],
        "answer": answer,
        "reasoning": reasoning,
        "error": error,
    }
    with progress_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    GENERATION_CONFIG.update(
        {
            "do_sample": str(args.greedy).lower() not in {"1", "true", "yes"},
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
        }
    )

    model_path = Path(args.model_path or DEFAULT_MODEL_PATH)
    model_label = utils.sanitize_name(args.model_label or model_path.name)
    jobs, results_by_image, output_path = utils.prepare_run(args, model_label)

    print(f"Model: {model_path}", flush=True)
    print(f"Question jobs: {len(jobs)}", flush=True)
    print(f"Batch size: {max(1, args.batch_size)}", flush=True)
    print(f"Output: {output_path}", flush=True)
    progress_path = resolve_progress_path(output_path, args.progress_file)
    print(f"Progress JSONL: {progress_path}", flush=True)

    if not jobs:
        utils.save_results(
            output_path,
            [utils.reorder_output_item(item) for item in results_by_image.values()],
        )
        print("Finished: 0 jobs, 0 errors", flush=True)
        print(f"Saved: {output_path}", flush=True)
        return

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("Loading model...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    print("Model loaded.", flush=True)

    if progress_path.exists():
        progress_path.unlink()

    completed = 0
    error_count = 0

    def record_result(job, answer, error="", reasoning=""):
        nonlocal completed, error_count

        utils.apply_answer(job, answer, error, reasoning)
        append_progress(progress_path, job, answer, error, reasoning)
        completed += 1
        error_count += int(bool(error))
        print(f"Completed {completed}/{len(jobs)}", flush=True)

    for batch_jobs in batched_by_image(jobs, args.batch_size):
        rel_image = batch_jobs[0]["relative_image_path"]
        print(f"Running batch: {len(batch_jobs)} jobs | {rel_image}", flush=True)

        missing_jobs = [job for job in batch_jobs if not job["image_path"].exists()]
        runnable_jobs = [job for job in batch_jobs if job["image_path"].exists()]
        for job in missing_jobs:
            answer = f"Error: Image not found: {job['image_path']}"
            record_result(job, answer, str(job["image_path"]), "")

        if not runnable_jobs:
            continue

        try:
            outputs = ask_batch_model(model, processor, runnable_jobs, args.max_new_tokens)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"Batch failed, falling back to single-job generation. Error: {exc}", flush=True)
            outputs = []
            for job in runnable_jobs:
                try:
                    outputs.append(ask_model(model, processor, job["prompt"], job["image_path"], args.max_new_tokens))
                except Exception as single_exc:
                    traceback.print_exc()
                    outputs.append((f"Error: {single_exc}", ""))

        for index, job in enumerate(runnable_jobs):
            if index >= len(outputs):
                record_result(job, "Error: Missing batch output", "Missing batch output", "")
                continue

            result = outputs[index]
            answer, reasoning = utils.split_model_result(result)
            error = answer.removeprefix("Error: ").strip() if answer.startswith("Error:") else ""
            record_result(job, answer, error, reasoning)

    utils.save_results(
        output_path,
        [utils.reorder_output_item(item) for item in results_by_image.values()],
    )
    print(f"Finished: {completed} jobs, {error_count} errors", flush=True)
    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

