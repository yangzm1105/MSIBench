import argparse
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("greedy", "true")
os.environ.setdefault("temperature", "0.0")
os.environ.setdefault("top_p", "1.0")
os.environ.setdefault("top_k", "0")
os.environ.setdefault("repetition_penalty", "1.0")
os.environ.setdefault("presence_penalty", "0.0")
os.environ.setdefault("out_seq_length", "4096")

import qa_utils as utils


DEFAULT_COMBINED_FILE = utils.DEFAULT_COMBINED_FILE
QUESTION_SPECS = utils.QUESTION_SPECS

DEFAULT_MODEL_PATH = "models/Kimi-VL-A3B-Instruct/"
DEFAULT_MODEL_LABEL = "kimi_vl_a3b_instruct_vllm"
MAX_NEW_TOKENS = int(os.environ.get("out_seq_length", "4096"))

THINK_BEGIN_TOKEN = "◁think▷"
THINK_END_TOKEN = "◁/think▷"

VLLM_CONFIG = {
    "trust_remote_code": True,
    "max_num_seqs": 8,
    "max_model_len": 131072,
    "limit_mm_per_prompt": {"image": 256},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run local Kimi-VL-A3B tests with vLLM.")
    utils.add_common_args(parser, MAX_NEW_TOKENS)
    parser.add_argument("--max-num-seqs", type=int, default=VLLM_CONFIG["max_num_seqs"])
    parser.add_argument("--max-model-len", type=int, default=VLLM_CONFIG["max_model_len"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--greedy", default=os.environ.get("greedy", "true"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("temperature", "0.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("top_p", "1.0")))
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("top_k", "0")))
    parser.add_argument("--repetition-penalty", type=float, default=float(os.environ.get("repetition_penalty", "1.1")))
    parser.add_argument("--presence-penalty", type=float, default=float(os.environ.get("presence_penalty", "0.0")))
    return parser.parse_args()


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def split_response(text):
    if text is None:
        return "", ""

    text = text.strip()
    reasoning = ""
    if THINK_BEGIN_TOKEN in text and THINK_END_TOKEN in text:
        before, text = text.split(THINK_END_TOKEN, 1)
        reasoning = before.replace(THINK_BEGIN_TOKEN, "").strip()
        text = text.strip()
    elif THINK_BEGIN_TOKEN in text:
        return "", text.replace(THINK_BEGIN_TOKEN, "").strip()
    if "</think>" in text:
        before, text = text.split("</think>", 1)
        reasoning = reasoning or before.replace("<think>", "").strip()
        text = text.strip()

    answer = text.replace("<think>", "").replace("</think>", "").strip()
    return answer, reasoning


def build_messages(prompt):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": ""},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def sampling_params(args):
    from vllm import SamplingParams

    return SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=0.0 if truthy(args.greedy) else args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        presence_penalty=args.presence_penalty,
    )


def ask_model(llm, processor, prompt, image_path, args):
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    text = processor.apply_chat_template(
        build_messages(prompt),
        add_generation_prompt=True,
        tokenize=False,
    )
    outputs = llm.generate(
        [{"prompt": text, "multi_modal_data": {"image": image}}],
        sampling_params=sampling_params(args),
        use_tqdm=False,
    )
    if not outputs or not outputs[0].outputs:
        return "", ""
    output = outputs[0].outputs[0]
    answer, reasoning = split_response(output.text)
    reasoning = reasoning or str(getattr(output, "reasoning_content", "") or "").strip()
    return answer, reasoning


def load_model(model_path, args):
    from transformers import AutoProcessor
    from vllm import LLM

    llm_kwargs = dict(VLLM_CONFIG)
    llm_kwargs["model"] = str(model_path)
    llm_kwargs["max_num_seqs"] = args.max_num_seqs
    llm_kwargs["max_model_len"] = args.max_model_len
    if args.gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization
    llm = LLM(**llm_kwargs)
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=True,
    )
    return llm, processor


def main():
    args = parse_args()
    model_path = Path(args.model_path or DEFAULT_MODEL_PATH)
    model_label = utils.sanitize_name(args.model_label or DEFAULT_MODEL_LABEL)
    utils.run_model_test(
        args,
        model_path,
        model_label,
        load_model,
        ask_model,
        specs=QUESTION_SPECS,
        extra_header=(
            ("Greedy", truthy(args.greedy)),
            ("Temperature", args.temperature),
            ("Top-p", args.top_p),
            ("Top-k", args.top_k),
            ("Repetition penalty", args.repetition_penalty),
            ("Presence penalty", args.presence_penalty),
        ),
    )


if __name__ == "__main__":
    main()

