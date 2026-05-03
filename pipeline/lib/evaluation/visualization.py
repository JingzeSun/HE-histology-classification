from pipeline.lib import config
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix


# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------

def plot_confusion_matrix(labels, predictions, class_names, title="Confusion matrix"):
    matrix = confusion_matrix(labels, predictions)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                format(matrix[i, j], "d"),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "black",
            )
    plt.tight_layout()
    return fig


# ------------------------------------------------------------
# Reliability Diagram
# ------------------------------------------------------------

def plot_reliability_diagram(logits, labels, n_bins=10, title="Reliability diagram"):
    probabilities = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    bin_acc = np.zeros(n_bins, dtype=float)
    bin_conf = np.zeros(n_bins, dtype=float)
    bin_counts = np.zeros(n_bins, dtype=int)

    for idx in range(n_bins):
        mask = (confidences > bins[idx]) & (confidences <= bins[idx + 1])
        if mask.any():
            bin_acc[idx] = accuracies[mask].mean()
            bin_conf[idx] = confidences[mask].mean()
            bin_counts[idx] = int(mask.sum())

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(bin_centers, bin_acc, marker="o", label="Accuracy")
    ax.plot(bin_centers, bin_conf, marker="s", label="Confidence")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    return fig


# ------------------------------------------------------------
# CAM Overlay
# ------------------------------------------------------------

def overlay_cam_on_image(image_path, cam_map, alpha=0.4):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE), Image.BILINEAR)
    heatmap = plt.get_cmap("jet")(cam_map)
    heatmap = Image.fromarray((heatmap[:, :, :3] * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    overlay = Image.blend(image, heatmap, alpha=alpha)
    return overlay
