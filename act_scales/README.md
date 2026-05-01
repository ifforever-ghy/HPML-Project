# Activation Channel Scales

Activation channel scales are generated artifacts and are not committed to this repository because `*.pt` files are ignored.

Generate project-specific OPT scales with `examples/generate_act_scales.py`, for example:

```bash
python examples/generate_act_scales.py \
  --model-name facebook/opt-125m \
  --output-path act_scales/opt-125m.pt
```

The original SmoothQuant project also provides compatible OPT and BLOOM scales on Hugging Face:
https://huggingface.co/mit-han-lab/smoothquant-scales
