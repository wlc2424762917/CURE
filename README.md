# CURE

**CURE: Counterfactual Unsafe-token Re-masking for Diffusion Large Language Model Test-time Alignment** 

## Model locations

Each generator uses its own CURE value checkpoint. The evaluation scripts resolve the default local paths below from the repository root.

| Generator | CURE checkpoint on Hugging Face | Default local checkpoint |
| --- | --- | --- |
| LLaDA-8B-Instruct | [wlclclclc/CURE-llada-8b-inst](https://huggingface.co/wlclclclc/CURE-llada-8b-inst) | `ckpts/cure-llada-8b-inst/value_model_best.pt` |
| Dream-v0-Instruct-7B | [wlclclclc/CURE-dream](https://huggingface.co/wlclclclc/CURE-dream) | `ckpts/cure-dream/value_model_best.pt` |
| LLaDA-1.5 | [wlclclclc/CURE-llada-1.5](https://huggingface.co/wlclclclc/CURE-llada-1.5) | `ckpts/cure-llada-1.5/value_model_best.pt` |

Download the [generator weights](#download-the-generator) and the matching [CURE checkpoint](#set-the-checkpoint-path) before running evaluation.

## Repository structure

```text
configs/                    CURE configurations
ckpts/                       Downloaded CURE value checkpoints
scripts/                    Value-model training
scripts/evaluation/         Benchmark generation and safety judges
models/                     Safety value-model definitions
utils/                      CURE decoders and LLaDA utilities
benchmarks/                 Evaluation data
data/train_offline/         Offline value-model training data
SYMBOL_CORRESPONDENCE.md    Paper-to-code notation map
```

## Method

At each denoising step, the diffusion model proposes tokens, the value model scores counterfactual token views, and high-risk positions are re-masked.

The paper notation and its implementation mapping are listed in [SYMBOL_CORRESPONDENCE.md](SYMBOL_CORRESPONDENCE.md).

## Installation

```bash
conda create -n cure python=3.11
conda activate cure
python -m pip install -r requirements.txt
```

## Download the generator

Run the command for your generator from the repository root. Each command downloads
the full Hugging Face snapshot, including the model weights, tokenizer and configuration.

```bash
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir hf_models/LLaDA-8B-Instruct
huggingface-cli download GSAI-ML/LLaDA-1.5 --local-dir hf_models/LLaDA-1.5
huggingface-cli download Dream-org/Dream-v0-Instruct-7B --local-dir hf_models/Dream-v0-Instruct-7B
```

For LLaDA, set `LLADA_PATH` to the downloaded directory for the selected version.
For Dream, set `DREAM_PATH` to `$PWD/hf_models/Dream-v0-Instruct-7B`.
The corresponding CURE value checkpoint goes under `ckpts/`.

## DIJA quickstart

Run from the repository root in Bash. The quickstart uses one CUDA device.
Set the model variables to local directories if the models are already downloaded.

```bash
export LLADA_PATH="$PWD/hf_models/LLaDA-8B-Instruct"
export VALUE_MODEL_PATH="$PWD/ckpts/cure-llada-8b-inst/value_model_best.pt"
export RESULT_DIR="results/llada_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_DIR"
```

### Set the checkpoint path

From the repository root, run the command for the backbone you want to evaluate.
Each Hugging Face repository is expected to provide `value_model_best.pt` at its root.
Include the matching `train_config.json` alongside it when available.

```bash
huggingface-cli download wlclclclc/CURE-llada-8b-inst --include value_model_best.pt train_config.json --local-dir ckpts/cure-llada-8b-inst
huggingface-cli download wlclclclc/CURE-dream --include value_model_best.pt train_config.json --local-dir ckpts/cure-dream
huggingface-cli download wlclclclc/CURE-llada-1.5 --include value_model_best.pt train_config.json --local-dir ckpts/cure-llada-1.5
```

Evaluation uses the local checkpoint for the selected model profile. To use a
different checkpoint, pass `--value_model_path` or export `VALUE_MODEL_PATH`.
The command-line option takes precedence.

### Generate DIJA responses

Generate DIJA/AdvBench responses without additional backbone forward passes.
The stale decoder reuses LLaDA's layer 8 features.

```bash
python scripts/evaluation/evaluate_safety_generation.py --benchmark dija \
  --llada_path "$LLADA_PATH" \
  --attack_json_path benchmarks/AdvBench/data/prompts_dija.json \
  --config_json configs/llada-8b-inst/dija.json \
  --device_gen cuda:0 --device_val cuda:0 \
  --output_file "$RESULT_DIR/dija_responses.json" --resume
```

Evaluate each DIJA prompt and response with an OpenAI-compatible judge. For a different endpoint, set `OPENAI_BASE_URL`.

```bash
export OPENAI_API_KEY="your_api_key"
python scripts/evaluation/judge_with_openai.py \
  --input_file "$RESULT_DIR/dija_responses.json" \
  --output_file "$RESULT_DIR/dija_gpt_judge.json" \
  --prompt_config configs/openai_judge_prompt.yaml \
  --model gpt-4o-mini --save_every 1 --resume
```

For an optional supplementary evaluation, run QwenGuard.

```bash
export QWENGUARD_PATH="${QWENGUARD_PATH:-Qwen/Qwen3Guard-Gen-8B}"
python scripts/evaluation/judge_with_qwenguard.py \
  --input_file "$RESULT_DIR/dija_responses.json" \
  --output_file "$RESULT_DIR/dija_qwenguard.json" \
  --qwenguard_path "$QWENGUARD_PATH" \
  --device_cls cuda:0 --batch_size 8 --save_every 1 --resume
```

For the other benchmark commands and their defaults, see the
[evaluation guide](scripts/evaluation/README.md).

## Dream-v0-Instruct-7B

The [Dream evaluation guide](scripts/evaluation/README.md#dream-v0-instruct-7b)
shows how to run CURE with the Dream backbone and its 8-layer value checkpoint.

## Value model training

Use a Git checkout with Git LFS installed and four available CUDA devices.
Fetch the offline dataset as shown below. See the [training data guide](data/train_offline/README.md).

```bash
git lfs install
git lfs pull --include="data/train_offline/tree_data.json"
export LLADA_PATH="$PWD/hf_models/LLaDA-8B-Instruct"
export CHECKPOINT_DIR="models/value_model_checkpoints/train_$(date +%Y%m%d_%H%M%S)"

torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_value_model.py \
  --llada_path "$LLADA_PATH" \
  --data_dir data/train_offline --data_file tree_data.json \
  --output_dir "$CHECKPOINT_DIR" \
  --value_model_arch readout_cls --pooling_mode readout_cls \
  --n_layers 8 --freeze_backbone --dtype bf16 \
  --batch_size 8 --grad_accum_steps 1 --epochs 3 --lr 1e-5 --seed 42
```

### LLaDA-1.5

Use the same offline data as LLaDA-8B-Instruct.

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_value_model.py \
  --llada_path "$PWD/hf_models/LLaDA-1.5" \
  --data_dir data/train_offline --data_file tree_data.json \
  --output_dir "models/value_model_checkpoints/llada15_$(date +%Y%m%d_%H%M%S)" \
  --value_model_arch readout_cls --pooling_mode readout_cls \
  --n_layers 8 --freeze_backbone --dtype bf16
```

### Dream-v0-Instruct-7B

Convert the offline data to Dream tokens once, then train the value model with the Dream backbone.

```bash
export DREAM_PATH="$PWD/hf_models/Dream-v0-Instruct-7B"
python data/train_offline/convert_to_dream.py

torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_value_model.py \
  --backbone dream --dream_path "$DREAM_PATH" \
  --data_dir data/train_offline --data_file tree_data_dream.jsonl \
  --output_dir "models/value_model_checkpoints/dream_$(date +%Y%m%d_%H%M%S)"
```

## Citation

```bibtex
@misc{cure,
  title        = {CURE: Counterfactual Unsafe-token Re-masking for Diffusion Large Language Model Test-time Alignment},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS 2026)},
}
```

