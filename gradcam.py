from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from model import ECGCnn1D


class GradCAM1D:
    """
    Computes 1D Grad-CAM importance weights over a single beat window (1, 1, seq_len)
    for a target class index using the final Conv1d layer inside ECGCnn1D.conv_blocks.
    """

    def __init__(self, model: ECGCnn1D, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else self._find_last_conv1d(model)

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    @staticmethod
    def _find_last_conv1d(model: ECGCnn1D) -> nn.Module:
        last_conv: Optional[nn.Module] = None
        for module in model.conv_blocks.modules():
            if isinstance(module, nn.Conv1d):
                last_conv = module
        if last_conv is None:
            raise ValueError("No nn.Conv1d layer found inside model.conv_blocks.")
        return last_conv

    def _save_activation(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_input: tuple, grad_output: tuple) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def generate(self, beat_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        beat_tensor: shape (1, 1, seq_len) or (1, seq_len)
        Returns a 1D numpy array of shape (seq_len,) normalized to [0.0, 1.0].
        """
        if beat_tensor.ndim == 2:
            x = beat_tensor.unsqueeze(0)
        elif beat_tensor.ndim == 3:
            x = beat_tensor
        else:
            raise ValueError(f"Expected 2D or 3D beat tensor, got shape {tuple(beat_tensor.shape)}")

        seq_len = int(x.shape[-1])
        device = next(self.model.parameters()).device
        x = x.to(device).detach().requires_grad_(True)

        self._activations = None
        self._gradients = None

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x)
        if target_class is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        else:
            class_idx = int(target_class)

        score = logits[:, class_idx].sum()
        score.backward()

        if was_training:
            self.model.train()

        if self._activations is None or self._gradients is None:
            return np.zeros(seq_len, dtype=np.float32)

        # acts: (1, C, L_feat), grads: (1, C, L_feat)
        acts = self._activations[0]
        grads = self._gradients[0]

        # Global average pool gradients across temporal feature steps -> (C,)
        weights = torch.mean(grads, dim=-1)
        cam = torch.sum(weights.unsqueeze(-1) * acts, dim=0)
        cam = torch.relu(cam)

        cam_np = cam.cpu().numpy().astype(np.float32)
        if cam_np.size == 0:
            return np.zeros(seq_len, dtype=np.float32)

        # Interpolate feature-map resolution back to full beat window length
        src_x = np.linspace(0.0, 1.0, num=len(cam_np), dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, num=seq_len, dtype=np.float32)
        cam_resized = np.interp(dst_x, src_x, cam_np).astype(np.float32)

        max_val = float(np.max(cam_resized))
        min_val = float(np.min(cam_resized))
        if max_val - min_val > 1e-8:
            cam_norm = (cam_resized - min_val) / (max_val - min_val)
        else:
            cam_norm = np.zeros(seq_len, dtype=np.float32)

        return np.clip(cam_norm, 0.0, 1.0)

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def compute_beat_gradcam(
    model: ECGCnn1D,
    beat_window: np.ndarray,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """
    Helper for a single beat_window of shape (1, seq_len) or (seq_len,).
    Returns normalized 1D Grad-CAM weights of shape (seq_len,).
    """
    arr = np.asarray(beat_window, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    tensor = torch.from_numpy(arr).unsqueeze(0)
    cam_engine = GradCAM1D(model)
    try:
        return cam_engine.generate(tensor, target_class=target_class)
    finally:
        cam_engine.close()


if __name__ == "__main__":
    from model import build_model

    m, _ = build_model(num_classes=5, seq_len=252, device="cpu")
    sample_beat = np.sin(np.linspace(0, 6 * np.pi, 252, dtype=np.float32))
    heatmap = compute_beat_gradcam(m, sample_beat, target_class=2)
    print("Grad-CAM shape:", heatmap.shape, "| min/max:", float(heatmap.min()), float(heatmap.max()))