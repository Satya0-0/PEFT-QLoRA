# Qwen2.5-Coder-3B QLoRA Fine-Tuning

Code and configuration for fine-tuning `Qwen/Qwen2.5-Coder-3B-Instruct` on the `m-a-p/CodeFeedback-Filtered-Instruction` dataset using 4-bit QLoRA with Unsloth and Hugging Face TRL, plus an evaluation of the base and fine-tuned models on MBPP+.

**Result:** MBPP+ pass@1 went from **62.4% to 69.8%** (+7.4 pp). See [Evaluation](#evaluation) for the method and [Possible Data Leakage](#possible-data-leakage) for the main caveat.

The setup supports two execution modes:
1. **`kaggle_smoke`**: A quick run (10 steps) on Kaggle T4 GPUs to verify memory limits, dataset filtering, and loss masking before spending money on cloud GPUs.
2. **`runpod_train`**: The full 2-epoch training run over 20,000 samples on RunPod GPUs.

---

## Artifacts

* **Model Weights (Hugging Face Hub):** [qwen2.5-coder-3b-sft-codefeedback](https://huggingface.co/Satya0-0/qwen2.5-coder-3b-sft-codefeedback/tree/main)
* **Evaluation Notebook:** [SLM_Evals.ipynb](SLM_Evals.ipynb)

---

## Technical Details

* **Base Model:** `Qwen/Qwen2.5-Coder-3B-Instruct`
* **Dataset:** `m-a-p/CodeFeedback-Filtered-Instruction`
* **Method:** 4-bit QLoRA (`bitsandbytes`) targeting all linear projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
* **Loss Masking:** Uses Unsloth's `train_on_responses_only` to compute cross-entropy loss exclusively on assistant code completions (ignoring prompt tokens).
* **Data Processing:** Drops empty entries, strips duplicate input queries, applies Qwen's chat template, and filters out sequence lengths greater than 2048 tokens.
* **Experiment Tracking:** Metrics automatically logged to Weights & Biases (W&B).

---

## Repository Structure

```text
.
├── config.py          # Central hyperparameter configuration profiles
├── train.py           # Dataset loading, formatting, loss masking, and training loop
├── upload_model.py    # Merges LoRA adapters into base weights and uploads to Hugging Face
├── SLM_Evals.ipynb    # Base vs. fine-tuned evaluation on MBPP / MBPP+
└── requirements.txt   # Dependencies
```

---

## Configuration Summary

| Setting | `kaggle_smoke` (Test Run) | `runpod_train` (Full Run) |
|---|---|---|
| **Max Samples** | 256 | 20,000 |
| **Duration** | 10 steps | 2 epochs |
| **Batch Size** | 1 per device | 2 per device |
| **Grad Accumulation** | 1 | 8 (Effective batch size = 16) |
| **Learning Rate** | `2e-4` (Cosine schedule) | `2e-4` (Cosine schedule) |
| **Optimizer** | `paged_adamw_8bit` | `paged_adamw_8bit` |
| **LoRA Rank ($r$) / Alpha ($\alpha$)** | 16 / 16 | 16 / 16 |
| **Eval & Save Strategy** | Every 10 steps | Every epoch |

---

## How to Run

### 1. Setup

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps xformers trl peft accelerate bitsandbytes
pip install -r requirements.txt
```

Set up W&B tracking:
```bash
wandb login
```

### 2. Run Training

**Test run (Kaggle T4 or local GPU):**
```bash
python train.py kaggle_smoke
```

**Full run (RunPod):**
```bash
python train.py runpod_train
```

### 3. Merge & Export

To merge the LoRA adapter with the base model and upload to Hugging Face:

```bash
huggingface-cli login
python upload_model.py
```

### 4. Evaluate

Run each model separately, changing `--model` and `--root`:

```bash
pip install -U "evalplus[vllm]" transformers accelerate datasets

# EvalPlus sends 7 stop strings per request; vLLM 0.35 allows 4 by default
export VLLM_MAX_STOP_STRINGS=16

evalplus.evaluate \
  --model "Satya0-0/qwen2.5-coder-3b-sft-codefeedback" \
  --dataset mbpp \
  --backend vllm \
  --tp 1 \
  --dtype float16 \
  --greedy \
  --root "results/sft_codefeedback"
```

In Colab, set the variable with `%env VLLM_MAX_STOP_STRINGS=16` instead of `export`.

---

## Evaluation

### Method

Both models were run through [EvalPlus](https://github.com/evalplus/evalplus) with identical settings, so the model is the only thing that changes.

| Setting | Value |
|---|---|
| **Benchmark** | MBPP (original tests) and MBPP+ (original + extra tests), 378 problems |
| **Metric** | pass@1: one solution per problem, which must pass every test |
| **Decoding** | Greedy (temperature 0, 1 sample) |
| **Backend** | vLLM 0.35.0, `float16` |
| **Hardware** | Google Colab, 1x Tesla T4 |

### Results

| Benchmark | Base | Fine-tuned | Change |
|---|---|---|---|
| **MBPP** | 75.4% (285/378) | 79.4% (300/378) | +4.0 pp |
| **MBPP+** | 62.4% (236/378) | **69.8% (264/378)** | **+7.4 pp** |

The base score matches the 62.4 MBPP+ figure [published for this model](https://arxiv.org/pdf/2412.11990).

Per-problem changes on MBPP+:

| Base → Fine-tuned | Problems |
|---|---|
| Fail → Pass (gains) | 34 |
| Pass → Fail (regressions) | 6 |
| Pass → Pass | 230 |
| Fail → Fail | 108 |

The MBPP+ gain is statistically significant (exact McNemar test, p < 0.0001; 95% CI roughly +4.2 to +10.6 pp).

### Possible Data Leakage

**The training data was not checked for overlap with MBPP, so part of the gain may come from the model having seen benchmark problems or solutions during fine-tuning.**

Signs that point to leakage:
* Ignoring variable names and comments, 83 fine-tuned solutions are identical to the EvalPlus reference solution, against 46 for the base model.
* Some gains rely on details the prompt does not give. For `dog_age` (Mbpp/264), the fine-tuned model used the reference's `10.5` multiplier for ages up to 2, but the prompt only shows `dog_age(12) == 61`.

Signs that point away from it:
* 73 of those 83 matches are to reference solutions of three lines or fewer, where identical code is likely by chance.
* Exact matches to the original MBPP solutions did not increase (26 for base, 23 for fine-tuned).

This evidence does not settle the question either way. The solution-matching check was done separately and is not in the notebook.

### Limitations

* MBPP+ covers short, self-contained Python functions. These results do not show improvement on larger or repository-level coding tasks.
* Only one benchmark and one training run were evaluated.

---

## Development & Tooling

* Built with **Unsloth**, **Hugging Face TRL / Transformers**, and **PyTorch**. Evaluated with **EvalPlus** and **vLLM**.
* **AI-generated code:** the code in this repository was written with AI tools and reviewed by me. **Cursor** generated the QLoRA training code, and **Gemini** generated the evaluation code.
