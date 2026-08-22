import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("greedy", "true")
os.environ.setdefault("temperature", "0.0")
os.environ.setdefault("top_p", "1.0")
os.environ.setdefault("top_k", "0")
os.environ.setdefault("repetition_penalty", "1.1")
os.environ.setdefault("presence_penalty", "0.0")
os.environ.setdefault("out_seq_length", "4096")

from PIL import Image

import qa_utils as utils


MODEL_PATHS = {
    "gemma3": "models/Gemma3-12B",
    "glm46v": "models/GLM-4.6V-Flash",
}

MODEL_LABELS = {
    "gemma3": "gemma3_12b_transformers",
    "glm46v": "glm46v_flash_thinking_transformers",
}

DEFAULT_MODEL = "gemma3"
DEFAULT_ATTENTION = "sdpa"
DEFAULT_DTYPE = "bfloat16"
MAX_NEW_TOKENS = int(os.environ.get("out_seq_length", "4096"))

THINK_BEGIN_TOKEN = "◁think▷"
THINK_END_TOKEN = "◁/think▷"
STOP_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|end|>",
    "<end_of_turn>",
)
SPECIAL_TOKEN_PAIRS = (
    ("<|begin_of_box|>", "<|end_of_box|>"),
)
SPECIAL_TOKEN_RE = re.compile(r"<\|(?:begin|end)_of_[^|>]+?\|>")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run local Transformers VLM tests on generated image questions."
    )
    parser.add_argument(
        "--model",
        help="Model key (gemma3/glm46v) or checkpoint path.",
    )
    utils.add_common_args(parser, MAX_NEW_TOKENS, include_model_alias=False)
    parser.add_argument("--attn-implementation", default=DEFAULT_ATTENTION)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--greedy", default=os.environ.get("greedy", "true"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("temperature", "0.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("top_p", "1.0")))
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("top_k", "0")))
    parser.add_argument("--repetition-penalty", type=float, default=float(os.environ.get("repetition_penalty", "1.0")))
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=float(os.environ.get("presence_penalty", "0.0")),
        help="Accepted for CLI compatibility; Transformers generate ignores it.",
    )
    parser.add_argument(
        "--thinking",
        choices=("enabled", "disabled"),
        default=None,
        help="Chat-template thinking mode for models that support it, such as GLM-4.6V.",
    )
    parser.add_argument("--disable-thinking", action="store_true", help="Alias for --thinking disabled.")
    return parser.parse_args()


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def resolve_model(args):
    model_text = args.model or DEFAULT_MODEL
    if args.model_path:
        model_path = Path(args.model_path)
        model_label = args.model_label or model_path.name
        return model_path, utils.sanitize_name(model_label)

    if model_text in MODEL_PATHS:
        model_label = args.model_label or MODEL_LABELS[model_text]
        if model_text == "glm46v" and not thinking_enabled(args) and not args.model_label:
            model_label = "glm46v_flash_nothink_transformers"
        return Path(MODEL_PATHS[model_text]), utils.sanitize_name(model_label)

    model_path = Path(model_text)
    return model_path, utils.sanitize_name(args.model_label or model_path.name)


def thinking_enabled(args):
    if args.disable_thinking:
        return False
    if args.thinking == "disabled":
        return False
    return True


def is_glm46v_model(model_path):
    return "glm-4.6v-flash" in str(model_path).lower()


def load_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


def build_messages(prompt, image_path):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": load_image(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def build_glm_messages(prompt, image):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def clean_special_tokens(text):
    text = str(text or "").strip()
    for begin_token, end_token in SPECIAL_TOKEN_PAIRS:
        if text.startswith(begin_token) and text.endswith(end_token):
            text = text[len(begin_token):-len(end_token)].strip()
    return SPECIAL_TOKEN_RE.sub("", text).strip()


def split_response(text):
    text = str(text or "").strip()
    for token in STOP_TOKENS:
        if token in text:
            text = text.split(token, 1)[0].strip()

    reasoning = ""
    if THINK_BEGIN_TOKEN in text and THINK_END_TOKEN in text:
        before, text = text.split(THINK_END_TOKEN, 1)
        reasoning = clean_special_tokens(before.replace(THINK_BEGIN_TOKEN, ""))
        text = text.strip()
    elif THINK_BEGIN_TOKEN in text:
        return "", clean_special_tokens(text.replace(THINK_BEGIN_TOKEN, ""))

    if "</think>" in text:
        before, text = text.split("</think>", 1)
        reasoning = reasoning or clean_special_tokens(before.replace("<think>", ""))
        text = text.strip()
    elif "<think>" in text:
        return "", clean_special_tokens(text.replace("<think>", ""))

    answer = clean_special_tokens(text.replace("<think>", "").replace("</think>", ""))
    return answer, reasoning


def generation_kwargs(args):
    do_sample = not truthy(args.greedy)
    kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        kwargs.update(
            {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
            }
        )
    if args.repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = args.repetition_penalty
    return kwargs


def ask_model(model, processor, prompt, image_path, args):
    inputs = processor.apply_chat_template(
        build_messages(prompt, image_path),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    import torch

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs(args))
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return split_response(output)


def ask_glm_model(model, processor, prompt, image_path, args):
    image = load_image(image_path)
    chat_text = processor.apply_chat_template(
        build_glm_messages(prompt, image),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking_enabled(args),
    )
    inputs = processor(
        text=[chat_text],
        images=[image],
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    import torch

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs(args))
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return split_response(output)


def ask_runtime_model(model, processor, prompt, image_path, args):
    if is_glm46v_model(args.model_path_for_runtime):
        return ask_glm_model(model, processor, prompt, image_path, args)
    return ask_model(model, processor, prompt, image_path, args)


def load_model_and_processor(model_path, args):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    if not is_glm46v_model(model_path):
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_path),
            dtype=getattr(torch, args.dtype),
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
        return model, processor

    from transformers import (
        AutoTokenizer,
        Glm4vForConditionalGeneration,
        Glm4vImageProcessor,
        Glm4vProcessor,
        Glm4vVideoProcessor,
    )

    config = AutoConfig.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    image_processor = Glm4vImageProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    video_processor = Glm4vVideoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
    )
    processor = Glm4vProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=tokenizer.chat_template,
    )
    model = Glm4vForConditionalGeneration.from_pretrained(
        str(model_path),
        config=config,
        dtype=getattr(torch, args.dtype),
        attn_implementation=args.attn_implementation,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    return model, processor


def main():
    args = parse_args()
    model_path, model_label = resolve_model(args)
    args.model_path_for_runtime = model_path
    utils.run_model_test(
        args,
        model_path,
        model_label,
        load_model_and_processor,
        ask_runtime_model,
        extra_header=(
            ("Greedy", truthy(args.greedy)),
            ("Temperature", args.temperature),
            ("Top-p", args.top_p),
            ("Top-k", args.top_k),
            ("Repetition penalty", args.repetition_penalty),
            ("Presence penalty", args.presence_penalty),
            ("Thinking", "enabled" if thinking_enabled(args) else "disabled"),
        ),
    )


if __name__ == "__main__":
    main()

