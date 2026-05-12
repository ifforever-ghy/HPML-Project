# Adaptive SmoothQuant for Efficient LLM Quantization

## 1. Project Description

Large Language Model (LLM) inference is memory- and compute-intensive. Post-training quantization (PTQ), especially W8A8 quantization with INT8 weights and INT8 activations, can reduce inference cost. However, activation outliers in LLMs make activation quantization difficult and can lead to severe accuracy degradation.

This project builds on **SmoothQuant**, which migrates quantization difficulty from activations to weights through a mathematically equivalent smoothing transformation. The original SmoothQuant method usually applies a single global smoothing strength `alpha` across channels. Our project extends this idea by implementing an **adaptive per-channel alpha setting**, where each input channel receives its own smoothing strength based on activation and weight statistics.

The goal is to improve W8A8 quantization accuracy and robustness while preserving the same SmoothQuant inference structure.

This project is based on the official SmoothQuant implementation from MIT Han Lab: https://github.com/mit-han-lab/smoothquant. We reused the original SmoothQuant codebase and added our adaptive per-channel alpha modification on top of it.

---

## 2. Method Overview

### 2.1 Baseline SmoothQuant

For a linear layer:

```math
Y = XW
```

SmoothQuant applies the equivalent transformation:

```math
Y = (X \cdot \mathrm{diag}(s)^{-1})(\mathrm{diag}(s) \cdot W)
```

where the smoothing factor for channel `j` is:

```math
s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}
```

The scalar `alpha` controls how much quantization difficulty is migrated from activations to weights.

### 2.2 Our Extension: Per-Channel Adaptive Alpha

Instead of using one global scalar alpha, we compute a per-channel alpha vector:

```math
\alpha = [\alpha_1, \alpha_2, \ldots, \alpha_{C_{in}}]
```

For each input channel, we first compute a difficulty score:

```math
score_j = \log(act\_scale_j) - \log(weight\_scale_j)
```

A larger score means the activation channel is relatively harder to quantize than the corresponding weight channel.

The score is robustly normalized inside each layer/projection, and then mapped into a bounded alpha range:

```math
\alpha_j =
\alpha_{\min}
+
(\alpha_{\max} - \alpha_{\min})
\cdot
\sigma(\alpha_{\text{slope}} \cdot score_j)
```

where:

```math
\sigma(x) = \frac{1}{1 + e^{-x}}
```

Default setting:

```text
alpha_min = 0.35
alpha_max = 0.65
alpha_slope = 1.0
```

Interpretation:

- Larger `alpha_j`: migrate more quantization difficulty from activation to weight.
- Smaller `alpha_j`: avoid over-smoothing channels where activation is not the bottleneck.
- Bounded alpha range prevents overly aggressive migration.

---

## 3. Project Milestones and Completion Status

| Milestone | Status | Description |
|---|---:|---|
| Understand SmoothQuant paper and codebase | Completed | Studied SmoothQuant PTQ pipeline, activation smoothing, fake quantization, and evaluation scripts. |
| Reproduce baseline SmoothQuant | Completed | Ran FP16, naive W8A8, and SmoothQuant global alpha baselines. |
| Implement per-channel adaptive alpha | Completed | Added adaptive alpha vector generation based on activation and weight scales. |
| Run OPT-125M sanity check | Completed | Verified that the modified pipeline works on a small OPT model. |
| Run OPT-6.7B main evaluation | Completed | Evaluated FP16, naive W8A8, SmoothQuant global alpha, and per-channel adaptive alpha. |
| Run OPT-13B main evaluation | Completed | Evaluated FP16, naive W8A8, SmoothQuant global alpha, and per-channel adaptive alpha. |
| Alpha range ablation | Completed | Compared conservative, default, and aggressive alpha ranges. |
| Latency / memory benchmarking | Not completed | Current experiments focus on accuracy. Runtime and memory measurements can be added later. |

---

## 4. Repository and Code Structure

The repository is based on the original SmoothQuant codebase, with additional modifications for adaptive per-channel alpha.

```text
smoothquant/
├── smoothquant/
│   ├── smooth.py                 # SmoothQuant smoothing functions for supported LLM architectures
│   ├── fake_quant.py             # Fake INT8 quantization modules
│   ├── ppl_eval.py               # Perplexity evaluation script
│   ├── channel_alpha.py          # Per-channel adaptive alpha generation
│   └── ...
│
├── examples/
│   ├── generate_act_scales.py    # Calibration script for collecting activation scales
│   ├── eval_sq_tasks.py          # lm-eval task evaluation script
│   └── ...
│
├── act_scales/
│   ├── opt-125m.pt               # Calibration activation scales for OPT-125M
│   ├── opt-6.7b.pt               # Calibration activation scales for OPT-6.7B
│   └── opt-13b.pt                # Calibration activation scales for OPT-13B
│
├── results/
│
├── HPML_Project.ipynb            # Colab notebook for setup, calibration, and experiments
└── README.md
```

### Key Modified Component

The main added component is:

```text
smoothquant/channel_alpha.py
```

It supports three alpha modes:

| Mode | Description |
|---|---|
| `scalar` | Original SmoothQuant behavior. All channels use the same alpha. |
| `per_channel_auto` | Automatically computes one alpha value per input channel. |
| `explicit` | Uses a user-provided alpha tensor or alpha dictionary. |

---

## 5. Environment Setup

The experiments were run in a Google Colab / A100 GPU environment.

### 5.1 Install Dependencies

```bash
pip install -q transformers==4.36.0 accelerate datasets zstandard sentencepiece tqdm
pip install -q "lm_eval[hf]"
```

Install the local SmoothQuant package:

```bash
cd /content/smoothquant
pip install -q -e .
```

Check GPU:

```bash
nvidia-smi
```

---

## 6. Example Commands to Execute the Code

### 6.1 Download Calibration Dataset

```bash
wget -O dataset/val.jsonl.zst \
  https://huggingface.co/datasets/mit-han-lab/pile-val-backup/resolve/main/val.jsonl.zst
```

### 6.2 Generate Activation Scales

OPT-125M:

```bash
python examples/generate_act_scales.py \
  --model-name facebook/opt-125m \
  --output-path act_scales/opt-125m.pt \
  --num-samples 128 \
  --seq-len 512
```

OPT-6.7B:

```bash
python examples/generate_act_scales.py \
  --model-name facebook/opt-6.7b \
  --output-path act_scales/opt-6.7b.pt \
  --num-samples 512 \
  --seq-len 512
```

OPT-13B:

```bash
python examples/generate_act_scales.py \
  --model-name facebook/opt-13b \
  --output-path act_scales/opt-13b.pt \
  --num-samples 512 \
  --seq-len 512
```

### 6.3 Perplexity Evaluation on OPT-125M

FP16:

```bash
python smoothquant/ppl_eval.py \
  --model_path facebook/opt-125m \
  --n_samples 128
```

Naive W8A8:

```bash
python smoothquant/ppl_eval.py \
  --model_path facebook/opt-125m \
  --n_samples 128 \
  --quantize
```

SmoothQuant global alpha:

```bash
python smoothquant/ppl_eval.py \
  --model_path facebook/opt-125m \
  --act_scales_path act_scales/opt-125m.pt \
  --n_samples 128 \
  --smooth \
  --alpha 0.5 \
  --alpha_mode scalar \
  --quantize
```

Per-channel adaptive alpha:

```bash
python smoothquant/ppl_eval.py \
  --model_path facebook/opt-125m \
  --act_scales_path act_scales/opt-125m.pt \
  --n_samples 128 \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.35 \
  --alpha_max 0.65 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-125m-alpha-pc.pt \
  --quantize
```

### 6.4 Downstream Task Evaluation on OPT-6.7B

All downstream tables in this README report `acc` for HellaSwag, PIQA, and WinoGrande. We do **not** report `acc_norm` in the final results.

FP16:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --tasks hellaswag,piqa,winogrande \
  --batch_size 4 \
  --output_path results/opt-6.7b-fp16-full.json
```

Naive W8A8:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --tasks hellaswag,piqa,winogrande \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-naive-w8a8-per-tensor-full.json
```

SmoothQuant global alpha:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --act_scales_path act_scales/opt-6.7b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha 0.5 \
  --alpha_mode scalar \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-sq-scalar-per-tensor-full.json
```

Per-channel adaptive alpha, default range `[0.35, 0.65]`:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --act_scales_path act_scales/opt-6.7b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.35 \
  --alpha_max 0.65 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-6.7b-alpha-0.35-0.65-slope1.0.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-per-channel-alpha-0.35-0.65-slope1.0-full.json
```

Per-channel adaptive alpha, conservative range `[0.40, 0.60]`:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --act_scales_path act_scales/opt-6.7b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.40 \
  --alpha_max 0.60 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-6.7b-alpha-0.40-0.60-slope1.0.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-per-channel-alpha-0.40-0.60-slope1.0-full.json
```

Per-channel adaptive alpha, aggressive range `[0.30, 0.70]`:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-6.7b \
  --act_scales_path act_scales/opt-6.7b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.30 \
  --alpha_max 0.70 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-6.7b-alpha-0.30-0.70-slope1.0.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-per-channel-alpha-0.30-0.70-slope1.0-full.json
```

### 6.5 Downstream Task Evaluation on OPT-13B

FP16:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-13b \
  --tasks hellaswag,piqa,winogrande \
  --batch_size 4 \
  --output_path results/opt-13b-fp16-full.json
```

Naive W8A8:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-13b \
  --tasks hellaswag,piqa,winogrande \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-13b-naive-w8a8-per-tensor-full.json
```

SmoothQuant global alpha:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-13b \
  --act_scales_path act_scales/opt-13b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha 0.5 \
  --alpha_mode scalar \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-13b-sq-scalar-per-tensor-full.json
```

Per-channel adaptive alpha, conservative range `[0.40, 0.60]`:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-13b \
  --act_scales_path act_scales/opt-13b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.40 \
  --alpha_max 0.60 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-13b-alpha-0.40-0.60-slope1.0.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-13b-per-channel-alpha-0.40-0.60-slope1.0-full.json
```

Per-channel adaptive alpha, aggressive range `[0.30, 0.70]`:

```bash
python examples/eval_sq_tasks.py \
  --model_path facebook/opt-13b \
  --act_scales_path act_scales/opt-13b.pt \
  --tasks hellaswag,piqa,winogrande \
  --smooth \
  --alpha_mode per_channel_auto \
  --alpha_min 0.30 \
  --alpha_max 0.70 \
  --alpha_slope 1.0 \
  --save_alpha_path results/opt-13b-alpha-0.30-0.70-slope1.0.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-13b-per-channel-alpha-0.30-0.70-slope1.0-full.json
```

### 6.6 Extract `acc` from lm-eval Results

The result JSON may include both `acc` and `acc_norm` for some tasks. The tables below use `acc` for all three tasks.

```bash
python - results/opt-6.7b-fp16-full.json <<'PY'
import json, sys
path = sys.argv[1]
results = json.load(open(path))["results"]
tasks = ["hellaswag", "piqa", "winogrande"]
values = [results[t]["acc"] * 100 for t in tasks]
print(path)
for task, value in zip(tasks, values):
    print(f"{task}: {value:.2f}%")
print(f"avg: {sum(values) / len(values):.2f}%")
PY
```

---

## 7. Results and Observations

### 7.1 OPT-125M Sanity Check: WikiText Perplexity

Lower perplexity is better.

| Method | Perplexity ↓ |
|---|---:|
| **FP16** | **27.494** |
| Naive W8A8 | 27.747 |
| SmoothQuant global `alpha = 0.5` | 27.584 |
| Per-channel adaptive `alpha [0.35, 0.65]` | 27.563 |

Observation:

- OPT-125M is a small sanity-check model and does not show severe activation outlier problems.
- Naive W8A8 only slightly increases perplexity compared with FP16.
- Per-channel adaptive alpha slightly improves perplexity compared with global-alpha SmoothQuant.

### 7.2 OPT-6.7B Main Evaluation

For HellaSwag, PIQA, and WinoGrande, we report `acc`. Average is the arithmetic mean of the three `acc` values.

| Method | HellaSwag acc ↑ | PIQA acc ↑ | WinoGrande acc ↑ | Avg acc ↑ |
|---|---:|---:|---:|---:|
| **FP16** | **50.32%** | **76.61%** | 65.43% | **64.12%** |
| Naive W8A8 | 30.65% | 57.07% | 49.96% | 45.89% |
| SmoothQuant global `alpha = 0.5` | 50.15% | 75.90% | 64.33% | 63.46% |
| Per-channel adaptive `alpha [0.35, 0.65]` | 50.13% | 75.95% | 64.72% | 63.60% |
| Per-channel adaptive `alpha [0.40, 0.60]` | 50.28% | 76.22% | **65.75%** | 64.08% |
| Per-channel adaptive `alpha [0.30, 0.70]` | 50.18% | 75.95% | 64.48% | 63.54% |

Observation:

- Naive W8A8 causes a large average accuracy drop from 64.12% to 45.89%, showing that activation outliers are a major W8A8 bottleneck.
- SmoothQuant global `alpha = 0.5` recovers most of the accuracy, reaching 63.46% average accuracy.
- The conservative per-channel range `[0.40, 0.60]` gives the best adaptive result: 64.08% average accuracy, only 0.04 percentage points below FP16 and 0.62 percentage points above global-alpha SmoothQuant.
- The wider range `[0.30, 0.70]` performs worse than `[0.40, 0.60]`, suggesting that too much alpha freedom can over-adjust some channels.

### 7.3 OPT-13B Main Evaluation

For HellaSwag, PIQA, and WinoGrande, we report `acc`. Average is the arithmetic mean of the three `acc` values.

| Method | HellaSwag acc ↑ | PIQA acc ↑ | WinoGrande acc ↑ | Avg acc ↑ |
|---|---:|---:|---:|---:|
| FP16 | 52.10% | **76.17%** | **66.93%** | **65.07%** |
| Naive W8A8 | 26.53% | 52.99% | 51.38% | 43.63% |
| SmoothQuant global `alpha = 0.5` | 52.07% | 75.63% | 65.82% | 64.51% |
| Per-channel adaptive `alpha [0.40, 0.60]` | **52.22%** | 75.90% | 66.85% | 64.99% |
| Per-channel adaptive `alpha [0.30, 0.70]` | 52.10% | 75.90% | **66.93%** | 64.98% |

Observation:

- Naive W8A8 is even more damaging on OPT-13B, dropping average accuracy from 65.07% to 43.63%.
- SmoothQuant global `alpha = 0.5` recovers the majority of the lost accuracy, reaching 64.51% average accuracy.
- Per-channel adaptive alpha improves over global-alpha SmoothQuant. The `[0.40, 0.60]` range reaches 64.99% average accuracy, only 0.08 percentage points below FP16 and 0.48 percentage points above global SmoothQuant.
- The `[0.30, 0.70]` range ties FP16 on WinoGrande but is slightly lower than `[0.40, 0.60]` on average.

### 7.4 Average Accuracy Chart

OPT-6.7B average accuracy:

```text
FP16                         64.12% | ██████████████████████████████████████
Naive W8A8                   45.89% | ███████████████████████████
SQ global alpha=0.5          63.46% | █████████████████████████████████████
PC alpha [0.35,0.65]         63.60% | █████████████████████████████████████
PC alpha [0.40,0.60]         64.08% | ██████████████████████████████████████
PC alpha [0.30,0.70]         63.54% | █████████████████████████████████████
```

OPT-13B average accuracy:

```text
FP16                         65.07% | ██████████████████████████████████████
Naive W8A8                   43.63% | █████████████████████████
SQ global alpha=0.5          64.51% | █████████████████████████████████████
PC alpha [0.40,0.60]         64.99% | ██████████████████████████████████████
PC alpha [0.30,0.70]         64.98% | ██████████████████████████████████████
```

### 7.5 Alpha Range Ablation

| Setting | OPT-6.7B Avg acc ↑ | OPT-13B Avg acc ↑ | Observation |
|---|---:|---:|---|
| SmoothQuant global `alpha = 0.5` | 63.46% | 64.51% | Strong baseline; recovers most FP16 accuracy. |
| Per-channel `alpha [0.35, 0.65]` | 63.60% | Not reported | Slightly better than global alpha on OPT-6.7B. |
| Per-channel `alpha [0.40, 0.60]` | **64.08%** | **64.99%** | Best adaptive setting on both reported model sizes. |
| Per-channel `alpha [0.30, 0.70]` | 63.54% | 64.98% | Competitive on OPT-13B but less stable on OPT-6.7B. |

---

## 8. Main Observations

1. **All downstream task tables now use `acc`, not `acc_norm`.**  
   The absolute HellaSwag and PIQA numbers are therefore different from earlier `acc_norm`-based tables and should not be directly compared with them.

2. **Activation outliers are the key bottleneck for W8A8 quantization.**  
   Naive W8A8 drops average accuracy by 18.23 percentage points on OPT-6.7B and 21.44 percentage points on OPT-13B.

3. **SmoothQuant is an effective baseline.**  
   Global `alpha = 0.5` recovers most of the FP16 accuracy, reaching 63.46% on OPT-6.7B and 64.51% on OPT-13B.

4. **Per-channel adaptive alpha consistently improves over global alpha in the main runs.**  
   The best per-channel setting improves average accuracy over global SmoothQuant by 0.62 percentage points on OPT-6.7B and 0.48 percentage points on OPT-13B.

5. **The conservative alpha range `[0.40, 0.60]` is the most stable.**  
   It achieves the best average accuracy on both OPT-6.7B and OPT-13B. Wider ranges can match or improve a single task, but they are less stable on average.

6. **The main contribution is accuracy-oriented.**  
   Per-channel alpha does not directly reduce memory or latency beyond SmoothQuant itself. The expected runtime and memory benefits still come from the W8A8 quantization path.

---

## 9. Conclusion

This project implemented and evaluated an adaptive per-channel alpha extension to SmoothQuant. The method computes channel-wise smoothing strengths based on activation and weight scale statistics while preserving the original SmoothQuant inference structure.

Using `acc` for HellaSwag, PIQA, and WinoGrande, experiments show that naive W8A8 severely degrades accuracy, while SmoothQuant recovers most of the FP16 performance. The proposed per-channel adaptive alpha further improves over the global-alpha SmoothQuant baseline.

The strongest setting is the conservative per-channel range `[0.40, 0.60]`. It reaches 64.08% average accuracy on OPT-6.7B, compared with 63.46% for global SmoothQuant and 64.12% for FP16. On OPT-13B, it reaches 64.99% average accuracy, compared with 64.51% for global SmoothQuant and 65.07% for FP16.

These results suggest that per-channel smoothing strength can make SmoothQuant more robust, but the alpha range should be constrained. Too wide a range may over-smooth or under-smooth individual channels and reduce average accuracy.

Future work includes testing more model families such as LLaMA and Qwen, measuring real INT8 latency and GPU memory savings, exploring automatic alpha search, and directly optimizing the SmoothQuant scaling matrix.

---

## 10. References

- SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
- MIT Han Lab SmoothQuant GitHub repository
- EleutherAI lm-evaluation-harness
- HuggingFace Transformers
