import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Resize


# ------------------------------------------------------------
# Target Layer Selection
# ------------------------------------------------------------

def select_target_layer(model, model_name: str):
    if model_name == "mobilenet":
        if hasattr(model, "features"):
            return model.features[-1]
        if hasattr(model, "backbone") and hasattr(model.backbone, "features"):
            return model.backbone.features[-1]
        raise ValueError("mobilenet: cannot locate features module on this wrapper.")
    if model_name == "vit":
        if hasattr(model, "backbone") and hasattr(model.backbone, "conv_proj"):
            return model.backbone.conv_proj         # StagewiseViT / e2e ViT
        if hasattr(model, "conv_proj"):
            return model.conv_proj                  # raw torchvision ViT
        raise ValueError("vit: cannot locate conv_proj on this wrapper.")
    if model_name == "resnet":
        # Three wrappers in the wild:
        #   1) Jianhao's L1 — vanilla torchvision ResNet18 with fc swapped → top-level layer4
        #   2) _ResNet18Spatial (pipeline.stagewise.model) → resnet.layer4
        #   3) e2e ResNet (pipeline.e2e.models.resnet_hierarchy) → backbone.layer4
        if hasattr(model, "layer4"):
            return model.layer4[-1]
        if hasattr(model, "resnet") and hasattr(model.resnet, "layer4"):
            return model.resnet.layer4[-1]
        if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
            return model.backbone.layer4[-1]
        raise ValueError("resnet: cannot locate layer4 on this wrapper.")
    if model_name == "foundation":
        # Pathology foundation backbones expose a different attribute layout:
        # - Phikon (HuggingFace ViT wrapped via _PhikonWrap.hf):
        #     backbone.hf.embeddings.patch_embeddings.projection
        #     Conv2d(3, 768, kernel=16, stride=16) → output (B, 768, 14, 14)
        # - UNI (timm vit_large_patch16_224):
        #     backbone.patch_embed.proj
        #     Conv2d(3, 1024, kernel=16, stride=16) → output (B, 1024, 14, 14)
        # - Virchow2 (timm vit_huge_patch14_224 wrapped via _Virchow2Wrap.model):
        #     backbone.model.patch_embed.proj
        #     Conv2d(3, 1280, kernel=14, stride=14) → output (B, 1280, 16, 16)
        # All three produce (B, C, h, w) tensors that Score-CAM can hook the same way
        # it hooks ViT's `conv_proj`.
        backbone = model.backbone
        if hasattr(backbone, "hf") and hasattr(backbone.hf, "embeddings"):
            return backbone.hf.embeddings.patch_embeddings.projection  # Phikon
        # Check Virchow2 wrap BEFORE plain timm — Virchow2 has both `.model` and
        # would also satisfy the second branch via property `.blocks` if added.
        if hasattr(backbone, "model") and hasattr(backbone.model, "patch_embed"):
            return backbone.model.patch_embed.proj  # Virchow2 (_Virchow2Wrap)
        if hasattr(backbone, "patch_embed") and hasattr(backbone.patch_embed, "proj"):
            return backbone.patch_embed.proj  # UNI / timm-style ViT
        raise ValueError(
            f"Foundation backbone type {type(backbone).__name__} not yet supported for Grad-CAM. "
            f"Add a branch to select_target_layer() for its patch-projection module."
        )
    raise ValueError(f"Unsupported model for Grad-CAM: {model_name}")


# ------------------------------------------------------------
# GradCAM (gradient-based, retained for CNN backbones)
# ------------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self.handles = []
        self._register_hooks(target_layer)

    def _register_hooks(self, target_layer):
        self.handles.append(target_layer.register_forward_hook(self._capture_activations))
        self.handles.append(target_layer.register_full_backward_hook(self._capture_gradients))

    def _capture_activations(self, module, input, output):
        self.activations = output.detach()

    def _capture_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, target_index: int = None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        # e2e/foundation models return a dict; stagewise/flat return a tensor.
        logits = output["lineage"] if isinstance(output, dict) else output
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


# ------------------------------------------------------------
# Heatmap Conversion
# ------------------------------------------------------------

def cam_to_heatmap(cam_map: np.ndarray, output_size=(224, 224)):
    heatmap = Image.fromarray(np.uint8(cam_map * 255), mode="L")
    heatmap = heatmap.resize(output_size, resample=Image.BILINEAR)
    return heatmap


# ------------------------------------------------------------
# ScoreCAM (gradient-free, default for ViT + CNN)
# ------------------------------------------------------------

class ScoreCAM:
    """
    Gradient-free Score-CAM for ViT and CNN backbones.
    Selects top-k activation channels (default 64) to keep inference cost manageable.
    For ViT-B/16 conv_proj this means 64 out of 768 channels, ~4 batched forward passes.
    """

    def __init__(self, model, target_layer, batch_size: int = 16, top_k: int = 64):
        self.model = model.eval()
        self.target_layer = target_layer
        self.batch_size = batch_size
        self.top_k = top_k

    def __call__(self, input_tensor: torch.Tensor, target_index: int = None):
        # Step 1: forward pass to capture activations and predicted class
        activations = {}

        def _hook(module, inp, out):
            activations["feat"] = out.detach()

        handle = self.target_layer.register_forward_hook(_hook)
        with torch.no_grad():
            output = self.model(input_tensor)
        handle.remove()

        # e2e/foundation models return a dict; stagewise/flat return a tensor.
        logits = output["lineage"] if isinstance(output, dict) else output
        if target_index is None:
            target_index = int(torch.argmax(logits, dim=1)[0])

        # acts: (C, h, w)  — for ViT-B/16 conv_proj: (768, 14, 14) at 224px
        acts = activations["feat"][0]
        C, h, w = acts.shape
        _, _, H, W = input_tensor.shape

        # Step 2: pick top-k channels by mean absolute activation
        importance = acts.abs().mean(dim=(1, 2))   # (C,)
        k = min(self.top_k, C)
        top_idx = torch.argsort(importance, descending=True)[:k]

        # Step 3: upsample selected channels to input size and normalise [0, 1]
        acts_up = F.interpolate(
            acts[top_idx].unsqueeze(0),   # (1, k, h, w)
            size=(H, W), mode="bilinear", align_corners=False,
        ).squeeze(0)                       # (k, H, W)

        a_min = acts_up.flatten(1).min(1)[0].view(k, 1, 1)
        a_max = acts_up.flatten(1).max(1)[0].view(k, 1, 1)
        acts_norm = (acts_up - a_min) / (a_max - a_min + 1e-8)

        # Step 4: score each masked input in mini-batches (no gradients needed)
        masked = input_tensor.expand(k, -1, -1, -1) * acts_norm.unsqueeze(1)  # (k,3,H,W)
        scores = torch.zeros(k, device=input_tensor.device)
        with torch.no_grad():
            for start in range(0, k, self.batch_size):
                batch = masked[start : start + self.batch_size]
                out = self.model(batch)
                out_logits = out["lineage"] if isinstance(out, dict) else out
                probs = torch.softmax(out_logits, dim=1)
                scores[start : start + self.batch_size] = probs[:, target_index]

        # Step 5: weighted sum → ReLU → normalise
        cam = (scores.view(k, 1, 1) * acts_norm).sum(0)   # (H, W)
        cam = torch.relu(cam).cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, target_index

    def release(self):
        pass  # no persistent hooks
