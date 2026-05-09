"""Flat-model variants of GradCAM (ResNet) and ScoreCAM (ViT).

Adapted from pipeline/lib/evaluation/gradcam.py, but reads raw 2D logits from
the flat classifier instead of `output["lineage"]`. Target class defaults to
the predicted flat class.
"""
import numpy as np
import torch
import torch.nn.functional as F


def select_target_layer(model, model_name: str):
    """Pick the conv layer to hook for CAM."""
    if model_name == "vit":
        return model.backbone.conv_proj
    if model_name == "resnet":
        return model.backbone.layer4[-1]
    raise ValueError(f"Unsupported model for CAM: {model_name}")


class GradCAM:
    """Gradient-based Class Activation Map. Used for ResNet (flat)."""

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self.handles = []
        self.handles.append(target_layer.register_forward_hook(self._capture_activations))
        self.handles.append(target_layer.register_full_backward_hook(self._capture_gradients))

    def _capture_activations(self, module, inp, out):
        self.activations = out.detach()

    def _capture_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, target_index: int = None):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if logits.ndim != 2:
            raise RuntimeError(f"Expected 2D logits from flat model, got shape {tuple(logits.shape)}")
        if target_index is None:
            target_index = int(torch.argmax(logits, dim=1)[0])
        score = logits[0, target_index]
        score.backward(retain_graph=True)

        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=0)).cpu().numpy()

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, target_index

    def release(self):
        for handle in self.handles:
            handle.remove()


class ScoreCAM:
    """Gradient-free Score-CAM. Used for ViT (flat).

    Picks top-k channels of the target layer by mean |activation| (default 64
    of 768 for ViT-B/16 conv_proj), upsamples them to input resolution,
    masks the input with each, and weights by the resulting target-class
    probability — yielding a saliency map without backprop.
    """

    def __init__(self, model, target_layer, batch_size: int = 16, top_k: int = 64):
        self.model = model.eval()
        self.target_layer = target_layer
        self.batch_size = batch_size
        self.top_k = top_k

    def __call__(self, input_tensor: torch.Tensor, target_index: int = None):
        activations = {}

        def _hook(module, inp, out):
            activations["feat"] = out.detach()

        handle = self.target_layer.register_forward_hook(_hook)
        with torch.no_grad():
            logits = self.model(input_tensor)
        handle.remove()

        if logits.ndim != 2:
            raise RuntimeError(f"Expected 2D logits from flat model, got shape {tuple(logits.shape)}")
        if target_index is None:
            target_index = int(torch.argmax(logits, dim=1)[0])

        acts = activations["feat"][0]
        C, h, w = acts.shape
        _, _, H, W = input_tensor.shape

        importance = acts.abs().mean(dim=(1, 2))
        k = min(self.top_k, C)
        top_idx = torch.argsort(importance, descending=True)[:k]

        acts_up = F.interpolate(
            acts[top_idx].unsqueeze(0),
            size=(H, W), mode="bilinear", align_corners=False,
        ).squeeze(0)

        a_min = acts_up.flatten(1).min(1)[0].view(k, 1, 1)
        a_max = acts_up.flatten(1).max(1)[0].view(k, 1, 1)
        acts_norm = (acts_up - a_min) / (a_max - a_min + 1e-8)

        masked = input_tensor.expand(k, -1, -1, -1) * acts_norm.unsqueeze(1)
        scores = torch.zeros(k, device=input_tensor.device)
        with torch.no_grad():
            for start in range(0, k, self.batch_size):
                batch = masked[start : start + self.batch_size]
                out = self.model(batch)
                probs = torch.softmax(out, dim=1)
                scores[start : start + self.batch_size] = probs[:, target_index]

        cam = (scores.view(k, 1, 1) * acts_norm).sum(0)
        cam = torch.relu(cam).cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, target_index

    def release(self):
        pass
