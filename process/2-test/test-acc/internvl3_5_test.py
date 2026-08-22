import argparse
import os
import warnings
from itertools import product
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from PIL import Image

import qa_utils as utils


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
T = None
InterpolationMode = None
torch = None

DEFAULT_MODEL_PATH = "models/InternVL3_5-8B-Instruct/"
MAX_NEW_TOKENS = int(os.environ.get("out_seq_length", "4096"))


def parse_args():
    parser = argparse.ArgumentParser(description="Run local InternVL3.5 tests on generated image questions.")
    utils.add_common_args(parser, MAX_NEW_TOKENS)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=float(os.environ.get("repetition_penalty", "1.0")),
    )
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--max-image-tiles", type=int, default=12)
    parser.add_argument("--device-map", help="Transformers device_map, e.g. auto, for large InternVL checkpoints.")
    parser.add_argument("--max-memory", help="Comma-separated max_memory, e.g. 0:78GiB,1:78GiB,cpu:200GiB.")
    return parser.parse_args()


def parse_max_memory(value):
    if not value:
        return None
    max_memory = {}
    for item in value.split(","):
        if not item.strip():
            continue
        key, sep, memory = item.partition(":")
        if not sep:
            raise ValueError(f"Invalid --max-memory item: {item!r}")
        key = key.strip()
        max_memory[int(key) if key.isdigit() else key] = memory.strip()
    return max_memory


def ensure_vision_imports():
    global T, InterpolationMode, torch
    if T is not None and InterpolationMode is not None and torch is not None:
        return

    import torch as torch_module
    import torchvision.transforms as transforms_module
    from torchvision.transforms.functional import InterpolationMode as interpolation_mode

    torch = torch_module
    T = transforms_module
    InterpolationMode = interpolation_mode


def build_transform(input_size):
    ensure_vision_imports()
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i, j in product(range(1, n + 1), range(1, n + 1))
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    cols = target_width // image_size
    for i in range(blocks):
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))

    return processed_images


def load_image(image, input_size=448, max_num=12):
    ensure_vision_imports()
    transform = build_transform(input_size)
    images = dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_num,
    )
    return torch.stack([transform(img) for img in images])


def model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def ask_model(model, tokenizer, prompt, image_path, args):
    prompt = prompt if "<image>" in prompt else f"<image>\n{prompt}"
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        pixel_values = load_image(
            image,
            input_size=args.image_size,
            max_num=args.max_image_tiles,
        ).to(device=model_device(model), dtype=torch.bfloat16)

    generation_config = {
        "num_beams": 1,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "repetition_penalty": args.repetition_penalty,
    }
    chat_result = model.chat(tokenizer, pixel_values, prompt, generation_config)
    if isinstance(chat_result, tuple):
        response = chat_result[0]
    else:
        response = chat_result
    return str(response).strip()


def load_model(model_path, args):
    ensure_vision_imports()
    warnings.filterwarnings("ignore", message=".*mistral.*regex.*")
    import transformers
    from modelscope import AutoModel, AutoTokenizer

    transformers.logging.set_verbosity_error()

    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "use_flash_attn": True,
        "trust_remote_code": True,
    }
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    max_memory = parse_max_memory(args.max_memory)
    if max_memory:
        load_kwargs["max_memory"] = max_memory

    model = AutoModel.from_pretrained(str(model_path), **load_kwargs).eval()
    if not args.device_map:
        model = model.cuda()
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        use_fast=False,
    )
    return model, tokenizer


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
    )


if __name__ == "__main__":
    main()

