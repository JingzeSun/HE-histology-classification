import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Resize


def select_target_layer(model, model_name: str):
    if model_name == "mobilenet":
        return model.features[-1]
    if model_name == "vit":
        return model.backbone.conv_proj
    if model_name == "resnet":
        return model.backbone.layer4[-1]
    raise ValueError(f"Unsupported model for Grad-CAM: {model_name}")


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
        logits = output["lineage"]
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


def cam_to_heatmap(cam_map: np.ndarray, output_size=(224, 224)):
    heatmap = Image.fromarray(np.uint8(cam_map * 255), mode="L")
    heatmap = heatmap.resize(output_size, resample=Image.BILINEAR)
    return heatmap
