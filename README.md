# Reproduction Code

```text
process/
├── 1-label/       Scene labeling and dataset sampling
├── 2-test/        Question construction and model evaluation
├── 3-action/      Action-task construction and evaluation
└── 4-mitigation/  SFT data preparation and training

prompt/            Prompt placeholders
requirements/      Environment-specific dependencies
model_registry.py  Local-model registry
utils.py           Shared utilities
run.py             Command-line entry point
```

List available workflows with:

```bash
python run.py list
```

Files under `prompt/` are placeholders.

## SFT

```text
data/tools/build_hybrid_dualview_sft.py  Hybrid dataset builder
run_experiment.py                       Unified MS-SWIFT training entry point
```

Training dependencies are listed in `requirements/sft.txt` and
`requirements/sft-qwen3.5.txt`.
