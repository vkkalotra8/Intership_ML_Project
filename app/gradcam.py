from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50


class FeatureGradCAM:
    """Optional visual explanation based on the final ResNet50 convolution block."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.weights = ResNet50_Weights.DEFAULT
        self.model = resnet50(weights=self.weights).to(device).eval()
        self.activations = None
        self.gradients = None
        self.model.layer4.register_forward_hook(self._save_activations)
        self.model.layer4.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def heatmap(self, image: Image.Image) -> np.ndarray:
        transform = self.weights.transforms()
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        target_score = logits.max()
        target_score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = torch.relu(cam)
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / max(cam.max() - cam.min(), 1e-8)
        return cam


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    image_array = np.array(image.convert("RGB"))
    heatmap = cv2.resize(heatmap, (image_array.shape[1], image_array.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_array, 1 - alpha, heatmap, alpha, 0)
    return Image.fromarray(overlay)
