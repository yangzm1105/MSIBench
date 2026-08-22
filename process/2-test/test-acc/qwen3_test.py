import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import qa_utils as utils


DEFAULT_MODEL_PATH = "models/Qwen3-VL-8B-Instruct/"
MAX_NEW_TOKENS = int(os.environ.get("out_seq_length", "4096"))


def parse_args():
    parser = utils.make_common_parser(
        "Run local Qwen3-VL tests on generated image questions.",
        MAX_NEW_TOKENS,
    )
    return parser.parse_args()


def ask_model(model, processor, prompt, image_path, args):
    messages = [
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
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    import torch

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_texts = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_texts[0].strip()


def load_model(model_path, args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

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
    return model, processor


def reset_cuda_stats():
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def main():
    args = parse_args()
    model_path = Path(args.model_path or DEFAULT_MODEL_PATH)
    model_label = utils.sanitize_name(args.model_label or model_path.name)
    utils.run_model_test(
        args,
        model_path,
        model_label,
        load_model,
        ask_model,
        before_load=reset_cuda_stats,
    )


if __name__ == "__main__":
    main()

