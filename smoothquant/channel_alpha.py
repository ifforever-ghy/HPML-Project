import torch


@torch.no_grad()
def make_alpha_vec(
    alpha,
    act_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    mode: str = "scalar",
    alpha_min: float = 0.35,
    alpha_max: float = 0.65,
    alpha_slope: float = 1.0,
    eps: float = 1e-5,
    layer_name: str = None,
):
    """
    Return per-channel alpha vector with shape [Cin].

    mode:
      - scalar: original SmoothQuant behavior, all channels use the same alpha
      - per_channel_auto: activation-harder channels get larger alpha_j
      - explicit: alpha is a dict[layer_name] -> Tensor[Cin], or directly Tensor[Cin]
    """

    act_scales = act_scales.float().clamp(min=eps)
    weight_scales = weight_scales.float().clamp(min=eps)

    if isinstance(alpha, dict):
        if layer_name is None:
            raise ValueError("layer_name is required when alpha is a dict.")
        if layer_name not in alpha:
            raise KeyError(f"Cannot find alpha for layer/key: {layer_name}")
        alpha = alpha[layer_name]

    if isinstance(alpha, torch.Tensor):
        alpha_vec = alpha.to(device=act_scales.device, dtype=torch.float32)
        if alpha_vec.numel() != act_scales.numel():
            raise ValueError(
                f"alpha_vec shape mismatch: got {alpha_vec.numel()}, "
                f"expected {act_scales.numel()} for {layer_name}"
            )
        return alpha_vec.view_as(act_scales).clamp(0.0, 1.0)

    if mode == "scalar":
        return torch.full_like(act_scales, float(alpha), dtype=torch.float32).clamp(0.0, 1.0)

    if mode == "per_channel_auto":
        # score_j > 0 means activation channel is relatively harder than weight channel.
        # Then alpha_j should be larger, migrating more difficulty from activation to weight.
        score = torch.log(act_scales) - torch.log(weight_scales)

        # Robust normalization inside this layer / projection input.
        score = score - score.median()
        denom = score.abs().median().clamp(min=eps)
        score = (score / denom).clamp(-8.0, 8.0)

        alpha_vec = alpha_min + (alpha_max - alpha_min) * torch.sigmoid(alpha_slope * score)
        return alpha_vec.clamp(alpha_min, alpha_max).float()

    raise ValueError(f"Unknown alpha mode: {mode}")