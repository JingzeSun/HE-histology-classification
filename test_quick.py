"""Quick test script: verify data loading, model forward pass, and basic training."""

import sys
from pathlib import Path

import torch

import config
from data_utils import _collect_samples, HierarchicalCellDataset
from models import create_model
from train.loop import train_epoch, eval_epoch
from torch.utils.data import DataLoader

print("=" * 60)
print("Quick Test: Data Loading + Model Forward Pass")
print("=" * 60)

# 1. Collect samples
print("\n1. Collecting samples from Data/...")
all_samples = _collect_samples(config.DATA_ROOT)
print(f"   Total samples found: {len(all_samples)}")

if len(all_samples) == 0:
    print("   ERROR: No samples found!")
    sys.exit(1)

# 2. Limit to small subset for quick test
sample_size = min(64, len(all_samples))
test_samples = all_samples[:sample_size]
print(f"   Using {sample_size} samples for quick test")

# 3. Create dataset and loader
print("\n2. Creating dataset and dataloader...")
dataset = HierarchicalCellDataset(test_samples, image_size=config.IMAGE_SIZE, augment=False)
loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
print(f"   Batches in test loader: {len(loader)}")

# 4. Load one batch and verify shapes
print("\n3. Loading first batch...")
images, lineage_labels, subtype_labels = next(iter(loader))
print(f"   Images shape: {images.shape}")
print(f"   Lineage labels: {lineage_labels}")
print(f"   Subtype labels: {subtype_labels}")

# 5. Create model and forward pass
print("\n4. Testing model (ViT)...")
subtype_counts = [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
model = create_model("vit", num_lineages=len(config.LINEAGES), subtype_counts=subtype_counts)
model = model.to(config.DEVICE)
print(f"   Model device: {config.DEVICE}")

with torch.no_grad():
    images = images.to(config.DEVICE)
    outputs = model(images)
    print(f"   Output keys: {outputs.keys()}")
    print(f"   Lineage logits shape: {outputs['lineage'].shape}")
    for head_name in outputs['subtype_logits'].keys():
        print(f"   Subtype {head_name} logits shape: {outputs['subtype_logits'][head_name].shape}")

# 6. Test training epoch (1 batch)
print("\n5. Testing training epoch (1 batch)...")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

def dummy_scheduler_step():
    pass

class DummyScheduler:
    def step(self):
        pass

scheduler = DummyScheduler()

try:
    train_loss = train_epoch(model, loader, optimizer, scheduler, config.DEVICE, subtype_counts)
    print(f"   Training loss: {train_loss:.4f}")
except Exception as e:
    print(f"   ERROR during training: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 7. Test evaluation epoch
print("\n6. Testing evaluation epoch...")
try:
    val_metrics = eval_epoch(model, loader, config.DEVICE, subtype_counts)
    print(f"   Val loss: {val_metrics['loss']:.4f}")
    print(f"   Lineage accuracy: {val_metrics['lineage_acc']:.4f}")
    print(f"   Subtype accuracy: {val_metrics['subtype_acc']:.4f}")
except Exception as e:
    print(f"   ERROR during evaluation: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All tests passed! Code is functional.")
print("=" * 60)
