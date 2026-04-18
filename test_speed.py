"""Speed comparison test for different backbones."""

import time
import torch
from torch.utils.data import DataLoader

import config
from data_utils import _collect_samples, HierarchicalCellDataset
from models import create_model

def test_model_speed(model_name, batch_size=16, num_batches=10):
    print(f"\nTesting {model_name} speed...")

    # Create model
    subtype_counts = [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    model = create_model(model_name, num_lineages=len(config.LINEAGES), subtype_counts=subtype_counts)
    model = model.to(config.DEVICE)
    model.eval()

    # Get some samples
    all_samples = _collect_samples(config.DATA_ROOT)
    test_samples = all_samples[:batch_size * num_batches]
    dataset = HierarchicalCellDataset(test_samples, image_size=config.IMAGE_SIZE, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Warmup
    with torch.no_grad():
        images, _, _ = next(iter(loader))
        images = images.to(config.DEVICE)
        _ = model(images)

    # Time inference
    start_time = time.time()
    with torch.no_grad():
        for images, _, _ in loader:
            images = images.to(config.DEVICE)
            _ = model(images)
    end_time = time.time()

    total_time = end_time - start_time
    total_images = len(test_samples)
    images_per_sec = total_images / total_time

    print(".2f")
    print(".2f")

    return images_per_sec

if __name__ == "__main__":
    print("Model Speed Comparison (Inference)")
    print("=" * 40)

    models = ["vit", "resnet", "mobilenet"]
    speeds = {}

    for model in models:
        try:
            speed = test_model_speed(model)
            speeds[model] = speed
        except Exception as e:
            print(f"Error testing {model}: {e}")
            speeds[model] = 0

    print("\n" + "=" * 40)
    print("Speed Comparison Summary:")
    for model, speed in speeds.items():
        print("2d")

    fastest = max(speeds, key=speeds.get)
    print(f"\nFastest: {fastest} ({speeds[fastest]:.1f} img/s)")