"""Grad-CAM / Grad-CAM++ for a trained PyTorch model.

``compute_cam`` re-runs the forward pass *with* gradients enabled on the chosen
target layer, back-propagates the score of the chosen class of the chosen head,
and returns a normalised activation map. The plain classification forward pass
(in ``model_service``) remains gradient-free.
"""
from __future__ import annotations

import numpy as np
import cv2


def compute_cam(
    forward_fn,
    target_layer,
    input_tensor,
    head: str,
    class_index: int,
    method: str = "gradcam",
) -> np.ndarray:
    """Return a float32 map in [0, 1] shaped like the target layer's spatial grid.

    forward_fn(tensor) -> dict[head_name, logits]
    """
    import torch  # imported lazily so the app still starts without PyTorch

    store: dict[str, torch.Tensor] = {}

    def fwd_hook(_module, _inp, out):
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        store["act"] = tensor
        if tensor.requires_grad:
            tensor.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            outputs = forward_fn(x)
            score = outputs[head][0, class_index]
            score.backward()
    finally:
        handle.remove()

    if "act" not in store or "grad" not in store:
        raise RuntimeError(
            "Grad-CAM could not capture gradients at the target layer. "
            "Check gradcam.target_layer in model_config.json."
        )
    act = store["act"].detach()[0]    # (K, h, w)
    grad = store["grad"].detach()[0]  # (K, h, w)
    if act.ndim != 3:
        raise RuntimeError(
            f"Target layer output has shape {tuple(act.shape)}; Grad-CAM needs a convolutional "
            "feature map (K, H, W). Choose a convolutional layer."
        )

    if method == "gradcampp":
        grad2, grad3 = grad ** 2, grad ** 3
        denom = 2 * grad2 + act.sum(dim=(1, 2), keepdim=True) * grad3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = grad2 / denom
        weights = (alpha * torch.relu(grad)).sum(dim=(1, 2))
    else:
        weights = grad.mean(dim=(1, 2))

    cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy().astype(np.float32)
    peak = float(cam.max())
    if peak <= 1e-12:
        return np.zeros_like(cam)
    return cam / peak


def render_cam(cam: np.ndarray, display_rgb: np.ndarray, alpha: float = 0.45):
    """Resize ``cam`` to the display image and return (heatmap_rgb, overlay_rgb) uint8 arrays."""
    h, w = display_rgb.shape[:2]
    resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    resized = np.clip(resized, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(display_rgb, 1 - alpha, heat_rgb, alpha, 0)
    return heat_rgb, overlay
