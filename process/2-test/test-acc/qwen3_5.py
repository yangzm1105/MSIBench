import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import qa_utils as utils
from PIL import Image


DEFAULT_MODEL_PATH = "models/Qwen3.5-9B/"
DEFAULT_MODEL_LABEL = "qwen3_5_9b"
DEFAULT_ATTENTION = "flash_attention_2"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_ENABLE_THINKING = True

DEFAULT_OPEN_ENDED_FILE = utils.DEFAULT_OPEN_ENDED_FILE
DEFAULT_TF_FILE = utils.DEFAULT_TF_FILE
DEFAULT_OPEN_ENDED_PROMPT = utils.DEFAULT_OPEN_ENDED_PROMPT
DEFAULT_TF_PROMPT = utils.DEFAULT_TF_PROMPT
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("out_seq_length", "4096"))

STOP_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|end|>",
)

GENERATION_CONFIG = {
    "do_sample": os.environ.get("greedy", "true").lower() not in {"1", "true", "yes"},
    "temperature": float(os.environ.get("temperature", "0.0")),
    "top_p": float(os.environ.get("top_p", "1.0")),
    "top_k": int(os.environ.get("top_k", "0")),
    "repetition_penalty": float(os.environ.get("repetition_penalty", "1.0")),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run local Qwen3.5-9B tests on generated image questions.")
    parser.add_argument("--model-path")
    parser.add_argument("--model-id", dest="model_path", help="Alias for --model-path.")
    parser.add_argument("--model", dest="model_path", help="Alias for --model-path.")
    parser.add_argument("--model-label")
    parser.add_argument("--questions-file", help="Single question JSON containing both open-ended and TF fields.")
    parser.add_argument("--sampled-questions", help="Alias for --questions-file.")
    parser.add_argument("--open-ended-questions", default=str(DEFAULT_OPEN_ENDED_FILE))
    parser.add_argument("--tf-questions", default=str(DEFAULT_TF_FILE))
    parser.add_argument("--open-ended-prompt", default=str(DEFAULT_OPEN_ENDED_PROMPT))
    parser.add_argument("--tf-prompt", default=str(DEFAULT_TF_PROMPT))
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument("--folder", nargs="*", help="Only test these folder names.")
    parser.add_argument("--image", help="Only test one image id or filename.")
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("open_ended", "tf"),
        default=("open_ended", "tf"),
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--attn-implementation", default=DEFAULT_ATTENTION)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--greedy", default=os.environ.get("greedy", "true"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("temperature", "0.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("top_p", "1.0")))
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("top_k", "0")))
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=float(os.environ.get("repetition_penalty", "1.1")),
    )
    return parser.parse_args()


def load_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


def build_messages(prompt, image_path):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": ""}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": load_image(image_path)},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def split_thinking_response(text):
    text = str(text or "").strip()
    for token in STOP_TOKENS:
        if token in text:
            text = text.split(token, 1)[0].strip()

    if "</think>" in text:
        _, text = text.split("</think>", 1)
        return text.strip()

    if "<think>" in text:
        return ""

    return text.replace("<think>", "").replace("</think>", "").strip()


def ask_model(model, processor, prompt, image_path, max_new_tokens, enable_thinking):
    inputs = processor.apply_chat_template(
        build_messages(prompt, image_path),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    import torch

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **GENERATION_CONFIG,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return split_thinking_response(output_text)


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
    model_label = utils.sanitize_name(args.model_label or DEFAULT_MODEL_LABEL)
    enable_thinking = DEFAULT_ENABLE_THINKING and not args.disable_thinking

    jobs, results_by_image, output_path = utils.prepare_run(args, model_label)

    print(f"Model: {model_path}", flush=True)
    print(f"Question jobs: {len(jobs)}", flush=True)
    print(f"Attention: {args.attn_implementation}", flush=True)
    print(f"Thinking: {enable_thinking}", flush=True)
    print(f"Output: {output_path}", flush=True)

    if not jobs:
        utils.save_results(output_path, [utils.reorder_output_item(item) for item in results_by_image.values()])
        print("Finished: 0 jobs, 0 errors", flush=True)
        print(f"Saved: {output_path}", flush=True)
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print("Loading model...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        dtype=getattr(torch, DEFAULT_DTYPE),
        attn_implementation=args.attn_implementation,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    print("Model loaded.", flush=True)

    completed = 0
    error_count = 0
    for job in jobs:
        job_started_at = time.monotonic()
        image_path = job["image_path"]
        rel_path = utils.relative_to_project(image_path)
        print(f"[{job['spec']['name']}] {rel_path} | {job['question_field']}", flush=True)

        if not image_path.exists():
            answer = f"Error: Image not found: {image_path}"
            error = f"Image not found: {rel_path}"
        else:
            try:
                answer = ask_model(model, processor, job["prompt"], image_path, args.max_new_tokens, enable_thinking)
                error = ""
            except Exception as exc:
                answer = f"Error: {exc}"
                error = str(exc)

        utils.apply_answer(job, answer, error, "")
        completed += 1
        error_count += int(bool(error))
        utils.save_results(output_path, [utils.reorder_output_item(item) for item in results_by_image.values()])
        duration = time.monotonic() - job_started_at
        status = "error" if error else "ok"
        print(
            f"[job-done] {completed}/{len(jobs)} | {status} | "
            f"{duration:.1f}s | answer_chars={len(str(answer or ''))} | "
            f"{rel_path} | {job['question_field']}",
            flush=True,
        )

    utils.save_results(output_path, [utils.reorder_output_item(item) for item in results_by_image.values()])
    print(f"Finished: {completed} jobs, {error_count} errors", flush=True)
    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

