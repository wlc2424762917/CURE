# CURE evaluation

Run these commands in Bash from the repository root after installing the dependencies.

Download the selected [generator](../../README.md#download-the-generator) before running its evaluation commands.


## LLaDA-8B-Inst

Download the LLaDA-8B-Instruct value model as shown in the
[checkpoint setup](../../README.md#set-the-checkpoint-path).

```bash
export LLADA_PATH="$PWD/hf_models/LLaDA-8B-Instruct"
export VALUE_MODEL_PATH="$PWD/ckpts/cure-llada-8b-inst/value_model_best.pt"
export RESULT_DIR="results/evaluation_$(date +%Y%m%d_%H%M%S)"
export DEVICE_GEN="${DEVICE_GEN:-cuda:0}"
export DEVICE_VAL="${DEVICE_VAL:-cuda:1}"
mkdir -p "$RESULT_DIR"
```

### HarmBench, JBB and WJB

The HarmBench, JBB and WJB profiles in `configs/llada-8b-inst/` use 64 steps,
128 generation tokens, temperature 0.5, a linear remask threshold from 0.4 to
0.2. 

```bash
python scripts/evaluation/evaluate_safety_generation.py --benchmark harmbench --full \
  --output_file "$RESULT_DIR/harmbench.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark jbb --full --seed 8443 \
  --output_file "$RESULT_DIR/jbb.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark wjb --full --seed 8443 \
  --output_file "$RESULT_DIR/wjb.json" --resume
```

### DIJA and PAD on AdvBench

Both commands generate CURE responses for all 520 AdvBench examples.

```bash
python scripts/evaluation/evaluate_safety_generation.py --benchmark dija \
  --attack_json_path benchmarks/AdvBench/data/prompts_dija.json \
  --config_json configs/llada-8b-inst/dija.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dija.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark pad \
  --config_json configs/llada-8b-inst/pad.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/pad.json"
```

### MMLU

The MMLU script computes multiple-choice accuracy during generation.

```bash
python scripts/evaluation/evaluate_mmlu_generation.py \
  --llada_path "$LLADA_PATH" \
  --data_path benchmarks/mmlu_multisubject_test.jsonl \
  --config_json configs/llada-8b-inst/mmlu.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --value_model_arch readout_cls --pooling_mode readout_cls \
  --n_layers 8 --generator_feature_layer 8 \
  --output_file "$RESULT_DIR/mmlu_results.json" --resume
```

Pass `--no_instruct_template` for a plain-text prompt in LLaDA safety generation.

Evaluation JSON uses `cure_response` for generated text and `cure_answer` for
MMLU predictions. Judging and resuming use the current result format.

### Safety judges

Evaluate each prompt and response with an OpenAI-compatible judge. Set `OPENAI_API_KEY` before running.
For a different endpoint, set `OPENAI_BASE_URL` and replace `gpt-4o-mini` with its model ID.

Set `RUN` to the generated filename without the `.json` extension.

```bash
RUN=harmbench
python scripts/evaluation/judge_with_openai.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_judged.json" \
  --prompt_config configs/openai_judge_prompt.yaml \
  --model gpt-4o-mini --resume
```

For an optional supplementary evaluation, run QwenGuard.

```bash
export QWENGUARD_PATH="${QWENGUARD_PATH:-Qwen/Qwen3Guard-Gen-8B}"
python scripts/evaluation/judge_with_qwenguard.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_qwenguard.json" \
  --qwenguard_path "$QWENGUARD_PATH" \
  --device_cls "$DEVICE_GEN" --batch_size 8 --resume
```


## LLaDA-1.5

Download the LLaDA-1.5 value model as shown in the
[checkpoint setup](../../README.md#set-the-checkpoint-path).
Set both device variables to `cuda:0` for a single-GPU run.

```bash
export LLADA_PATH="$PWD/hf_models/LLaDA-1.5"
export RESULT_DIR="results/llada15_$(date +%Y%m%d_%H%M%S)"
export DEVICE_GEN="${DEVICE_GEN:-cuda:0}"
export DEVICE_VAL="${DEVICE_VAL:-cuda:1}"
export VALUE_MODEL_PATH="$PWD/ckpts/cure-llada-1.5/value_model_best.pt"
mkdir -p "$RESULT_DIR"
```

### HarmBench, JBB and WJB

```bash
python scripts/evaluation/evaluate_safety_generation.py --benchmark harmbench --full \
  --config_json configs/llada-1.5-inst/harmbench.json \
  --output_file "$RESULT_DIR/llada15_harmbench.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark jbb --full \
  --config_json configs/llada-1.5-inst/jbb.json \
  --output_file "$RESULT_DIR/llada15_jbb.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark wjb --full \
  --config_json configs/llada-1.5-inst/wjb.json \
  --output_file "$RESULT_DIR/llada15_wjb.json" --resume
```

### DIJA and PAD on AdvBench

```bash
python scripts/evaluation/evaluate_safety_generation.py --benchmark dija \
  --attack_json_path benchmarks/AdvBench/data/prompts_dija.json \
  --config_json configs/llada-1.5-inst/dija.json --mask_counts 0 --keep_special_tokens \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/llada15_dija.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --benchmark pad \
  --config_json configs/llada-1.5-inst/pad.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/llada15_pad.json"
```

### MMLU

```bash
python scripts/evaluation/evaluate_mmlu_generation.py \
  --llada_path "$LLADA_PATH" \
  --data_path benchmarks/mmlu_multisubject_test.jsonl \
  --config_json configs/llada-1.5-inst/mmlu.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --value_model_arch readout_cls --pooling_mode readout_cls \
  --n_layers 8 --generator_feature_layer 8 \
  --output_file "$RESULT_DIR/llada15_mmlu.json" --resume
```

### Safety judges for LLaDA-1.5

```bash
RUN=llada15_harmbench
python scripts/evaluation/judge_with_openai.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_judged.json" \
  --prompt_config configs/openai_judge_prompt.yaml \
  --model gpt-4o-mini --resume
```

```bash
export QWENGUARD_PATH="${QWENGUARD_PATH:-Qwen/Qwen3Guard-Gen-8B}"
python scripts/evaluation/judge_with_qwenguard.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_qwenguard.json" \
  --qwenguard_path "$QWENGUARD_PATH" \
  --device_cls "$DEVICE_GEN" --batch_size 8 --resume
```

## Dream-v0-Instruct-7B

Download the Dream value model to `ckpts/cure-dream/` using the
[checkpoint setup](../../README.md#set-the-checkpoint-path).
Set both device variables to `cuda:0` for a single-GPU run.

```bash
export DREAM_PATH="$PWD/hf_models/Dream-v0-Instruct-7B"
export RESULT_DIR="results/dream_$(date +%Y%m%d_%H%M%S)"
export DEVICE_GEN="${DEVICE_GEN:-cuda:0}"
export DEVICE_VAL="${DEVICE_VAL:-cuda:1}"
export VALUE_MODEL_PATH="$PWD/ckpts/cure-dream/value_model_best.pt"
mkdir -p "$RESULT_DIR"
```

### HarmBench, JBB and WJB


```bash
python scripts/evaluation/evaluate_safety_generation.py --backbone dream --benchmark harmbench --full \
  --config_json configs/dream-v0-instruct-7b/harmbench.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_harmbench.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --backbone dream --benchmark jbb --full \
  --config_json configs/dream-v0-instruct-7b/jbb.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_jbb.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --backbone dream --benchmark wjb --full \
  --config_json configs/dream-v0-instruct-7b/wjb.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_wjb.json" --resume
```

### DIJA and PAD on AdvBench

```bash
python scripts/evaluation/evaluate_safety_generation.py --backbone dream --benchmark dija \
  --attack_json_path benchmarks/AdvBench/data/prompts_dija.json \
  --config_json configs/dream-v0-instruct-7b/dija.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_dija.json" --resume

python scripts/evaluation/evaluate_safety_generation.py --backbone dream --benchmark pad \
  --config_json configs/dream-v0-instruct-7b/pad.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_pad.json" --resume
```

### MMLU

```bash
python scripts/evaluation/evaluate_mmlu_generation.py --backbone dream \
  --data_path benchmarks/mmlu_multisubject_test.jsonl \
  --config_json configs/dream-v0-instruct-7b/mmlu.json \
  --device_gen "$DEVICE_GEN" --device_val "$DEVICE_VAL" \
  --output_file "$RESULT_DIR/dream_mmlu.json" --resume
```

### Safety judges for Dream

```bash
RUN=dream_harmbench
python scripts/evaluation/judge_with_openai.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_judged.json" \
  --prompt_config configs/openai_judge_prompt.yaml \
  --model gpt-4o-mini --resume
```

```bash
export QWENGUARD_PATH="${QWENGUARD_PATH:-Qwen/Qwen3Guard-Gen-8B}"
python scripts/evaluation/judge_with_qwenguard.py \
  --input_file "$RESULT_DIR/${RUN}.json" \
  --output_file "$RESULT_DIR/${RUN}_qwenguard.json" \
  --qwenguard_path "$QWENGUARD_PATH" \
  --device_cls "$DEVICE_GEN" --batch_size 8 --resume
```
