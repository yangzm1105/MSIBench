import importlib.util
from pathlib import Path


BASE_SCRIPT = Path(__file__).with_name("Kimi-VL-A3B-Instruct_test.py")


def load_base_module():
    spec = importlib.util.spec_from_file_location("kimi_vl_a3b_instruct_test", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    module = load_base_module()
    module.DEFAULT_MODEL_PATH = "models/Kimi-VL-A3B-Thinking-2506/"
    module.DEFAULT_MODEL_LABEL = "kimi_vl_a3b_thinking_2506_vllm"
    module.QUESTION_SPECS = tuple(
        {
            **spec,
            "default_input": module.DEFAULT_COMBINED_FILE,
        }
        for spec in module.QUESTION_SPECS
    )
    module.main()


if __name__ == "__main__":
    main()

