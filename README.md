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
│   └── opt-6.7b.pt               # Calibration activation scales for OPT-6.7B
│
├── results/
│   ├── opt-125m-fp16.json
│   ├── opt-125m-naive-w8a8.json
│   ├── opt-125m-sq-scalar.json
│   ├── opt-125m-sq-pc-alpha.json
│   ├── opt-6.7b-fp16-full.json
│   ├── opt-6.7b-naive-w8a8-per-tensor-full.json
│   ├── opt-6.7b-sq-scalar-per-tensor-full.json
│   ├── opt-6.7b-sq-pc-alpha-per-tensor-full.json
│   └── opt-6.7b-per-channel-alpha-0.30-0.70-slope1.0-full.json
│
├── HPML_Project.ipynb            # Colab notebook for setup, calibration, and experiments
└── README.md
```

Note: `act_scales/opt-125m.pt`, `act_scales/opt-6.7b.pt`, `results/opt-6.7b-per-channel-alpha-0.40-0.60-slope1.0-full.json`, and `results/opt-6.7b-per-channel-alpha-0.30-0.70-slope1.0-full.json` are generated artifacts. They are not required to inspect the implementation, but they are needed to reproduce the smoothing and alpha-range ablation experiments. Section 6 shows the exact commands for generating them from the existing code. `HPML_Project.ipynb` was used as an optional Colab workflow file and is not required for the Python scripts.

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

The experiments were run in Google Colab / A100 GPU environment. The committed result JSON files record `transformers_version: 5.0.0` and `lm_eval_version: 0.4.11`; use a compatible environment when reproducing the exact numbers.

### 5.1 Install Dependencies

```bash
pip install -q transformers==5.0.0 accelerate datasets zstandard sentencepiece tqdm
pip install -q "lm_eval[hf]==0.4.11"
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

The optional `smoothquant/opt.py` real-INT8 path imports `torch_int`. The evaluation commands in this README use the fake-quantization path in `smoothquant/fake_quant.py`, so `torch_int` is not required for the reported experiments.


---

## 6. Example Commands to Execute the Code

### 6.1 Download Calibration Dataset

```bash
mkdir -p dataset
wget -O dataset/val.jsonl.zst \
  https://huggingface.co/datasets/mit-han-lab/pile-val-backup/resolve/main/val.jsonl.zst
```

### 6.2 Generate Activation Scales

These commands generate the activation-scale files used by `--smooth`:

- `act_scales/opt-125m.pt`
- `act_scales/opt-6.7b.pt`

They store calibration activation statistics collected by `examples/generate_act_scales.py`. Generate them before running SmoothQuant or per-channel adaptive alpha evaluation commands.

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
  --save_alpha_path results/opt-6.7b-alpha-pc.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-sq-pc-alpha-per-tensor-full.json
```

Per-channel adaptive alpha, conservative range `[0.40, 0.60]`:

This command generates `results/opt-6.7b-per-channel-alpha-0.40-0.60-slope1.0-full.json`.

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
  --save_alpha_path results/opt-6.7b-alpha-pc.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-per-channel-alpha-0.40-0.60-slope1.0-full.json
```

Per-channel adaptive alpha, aggressive range `[0.30, 0.70]`:

This command generates `results/opt-6.7b-per-channel-alpha-0.30-0.70-slope1.0-full.json`.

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
  --save_alpha_path results/opt-6.7b-alpha-pc.pt \
  --quantize \
  --weight_quant per_tensor \
  --act_quant per_tensor \
  --quantize_bmm_input \
  --batch_size 4 \
  --output_path results/opt-6.7b-per-channel-alpha-0.30-0.70-slope1.0-full.json
```

---

## 7. Results and Observations

### 7.1 OPT-125M Sanity Check: WikiText Perplexity

Lower perplexity is better.

| Method | Perplexity ↓ |
|---|---:|
| FP16 | 27.494 |
| Naive W8A8 | 27.747 |
| SmoothQuant global alpha = 0.5 | 27.584 |
| Per-channel adaptive alpha `[0.35, 0.65]` | 27.563 |

Observation:

- OPT-125M is a small model and does not show severe activation outlier problems.
- Naive W8A8 only slightly increases perplexity.
- Per-channel adaptive alpha gives a small improvement over global alpha on perplexity.

### 7.2 OPT-125M Downstream Accuracy

For HellaSwag and PIQA, we report `acc_norm`. For WinoGrande, we report `acc`.

| Method | HellaSwag ↑ | PIQA ↑ | WinoGrande ↑ | Average ↑ |
|---|---:|---:|---:|---:|
| FP16 | 31.58% | 62.02% | 51.54% | 48.38% |
| Naive W8A8 | 31.48% | 61.43% | 51.22% | 48.04% |
| SmoothQuant global alpha = 0.5 | 31.74% | 62.02% | 52.17% | 48.64% |
| Per-channel adaptive alpha `[0.35, 0.65]` | 31.62% | 62.51% | 51.46% | 48.53% |

Observation:

- On OPT-125M, all methods are close, so this model mainly serves as a sanity check.
- SmoothQuant global alpha and per-channel alpha both work correctly in the evaluation pipeline.

### 7.3 OPT-6.7B Main Evaluation

For HellaSwag and PIQA, we report `acc_norm`. For WinoGrande, we report `acc`.

| Method | HellaSwag ↑ | PIQA ↑ | WinoGrande ↑ | Average ↑ |
|---|---:|---:|---:|---:|
| FP16 | 67.16% | 76.82% | 65.43% | 69.80% |
| Naive W8A8 | 35.50% | 56.47% | 49.96% | 47.31% |
| SmoothQuant global alpha = 0.5 | 67.01% | 76.55% | 64.33% | 69.29% |
| Per-channel adaptive alpha `[0.35, 0.65]` | 66.69% | 76.33% | 64.72% | 69.25% |
| **Per-channel adaptive alpha `[0.40, 0.60]`** | **66.96%** | **76.82%** | **65.75%** | **69.84%** |
| Per-channel adaptive alpha `[0.30, 0.70]` | 66.92% | 76.28% | 64.48% | 69.23% |

Observation:

- Naive W8A8 causes a large accuracy drop on OPT-6.7B, confirming that activation outliers are a major quantization bottleneck.
- SmoothQuant global alpha recovers most of the FP16 accuracy.
- The conservative per-channel adaptive alpha range `[0.40, 0.60]` achieves the best average accuracy in our experiments.
- The aggressive range `[0.30, 0.70]` does not improve results, suggesting that too much freedom in alpha may over-adjust some channels.

### 7.4 Accuracy Chart

Average accuracy on OPT-6.7B:

```text
FP16                         69.80% | ██████████████████████████████████████
Naive W8A8                   47.31% | ██████████████████████████
SQ global alpha=0.5          69.29% | █████████████████████████████████████
PC alpha [0.35,0.65]         69.25% | █████████████████████████████████████
PC alpha [0.40,0.60]         69.84% | ██████████████████████████████████████
PC alpha [0.30,0.70]         69.23% | █████████████████████████████████████
```

### 7.5 Alpha Range Ablation

| Alpha Range | Average Accuracy ↑ | Observation |
|---|---:|---|
| `[0.30, 0.70]` | 69.23% | More aggressive, but slightly worse than global alpha. |
| `[0.35, 0.65]` | 69.25% | Default range, competitive with global alpha. |
| `[0.40, 0.60]` | **69.84%** | Best result; conservative adaptation is more stable. |

---

## 8. Main Observations

1. **Activation outliers are the key bottleneck for W8A8 quantization.**  
   Naive W8A8 drops OPT-6.7B average accuracy from 69.80% to 47.31%.

2. **SmoothQuant is an effective baseline.**  
   Global alpha = 0.5 recovers most of the FP16 accuracy, reaching 69.29% average accuracy.

3. **Per-channel adaptive alpha improves flexibility.**  
   Instead of forcing all channels to share the same smoothing strength, our method assigns each channel a different alpha according to activation and weight scales.

4. **Alpha range matters.**  
   The conservative range `[0.40, 0.60]` performs best. Wider ranges may introduce too much variation and can over-smooth or under-smooth some channels.

5. **The main contribution is accuracy-oriented.**  
   Per-channel alpha does not directly reduce memory or latency beyond SmoothQuant itself. The expected runtime and memory benefits still come from the W8A8 quantization path.

---

## 9. Conclusion

This project implemented and evaluated an adaptive per-channel alpha extension to SmoothQuant. The method computes channel-wise smoothing strengths based on activation and weight scale statistics. Experiments on OPT-125M and OPT-6.7B show that the approach works correctly and can slightly improve average accuracy over the global-alpha SmoothQuant baseline when a conservative alpha range is used.

The best result is obtained with per-channel adaptive alpha in the range `[0.40, 0.60]`, achieving 69.84% average accuracy on OPT-6.7B across HellaSwag, PIQA, and WinoGrande, slightly above both FP16 and global-alpha SmoothQuant in this run.

Future work includes measuring real latency and GPU memory usage, testing larger OPT models, evaluating additional tasks, and exploring more stable layer-wise or hybrid layer-channel alpha strategies.

---

## 10. References

- SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
- MIT Han Lab SmoothQuant GitHub repository
- EleutherAI lm-evaluation-harness
- HuggingFace Transformers
