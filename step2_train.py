"""
STEP 2 — Train Tiger & Lion Classifier
========================================
Transfer learning using MobileNetV3-Small (lightest model, works on 8GB RAM, no GPU)
Expected time: ~10 minutes on CPU

Install first:
    pip install torch torchvision tqdm scikit-learn

Run AFTER step1_download.py
"""

import os
import json
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# ─── SETTINGS ─────────────────────────────────────────────────────────────
DATASET_DIR  = r"C:\Users\agash\Downloads\tiger_lion_dataset"
OUTPUT_DIR   = r"C:\Users\agash\Downloads\tiger_lion_model"
NUM_EPOCHS   = 15
BATCH_SIZE   = 16       # small batch → less RAM
IMAGE_SIZE   = 224
DEVICE       = torch.device("cpu")   # no GPU needed

os.makedirs(OUTPUT_DIR, exist_ok=True)
CLASS_NAMES = ["lion", "tiger"]      # alphabetical = folder order

print(f"Device : {DEVICE}")
print(f"Classes: {CLASS_NAMES}\n")

# ─── TRANSFORMS ───────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ─── DATASETS ─────────────────────────────────────────────────────────────
train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
val_ds   = datasets.ImageFolder(os.path.join(DATASET_DIR, "val"),   transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {len(train_ds)} images")
print(f"Val  : {len(val_ds)} images\n")

# ─── MODEL — MobileNetV3-Small (lightest, fastest on CPU) ─────────────────
model      = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

# Freeze all layers first
for param in model.parameters():
    param.requires_grad = False

# Replace classifier head for 2 classes
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)

# Only train the new head
for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params: {trainable:,} (head only — fast on CPU)\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ─── TRAINING LOOP ────────────────────────────────────────────────────────
best_acc     = 0.0
best_weights = None

print("═" * 50)
print("Training started...")
print("═" * 50)

for epoch in range(1, NUM_EPOCHS + 1):

    # Unfreeze full model at epoch 6 for fine-tuning
    if epoch == 6:
        print("\n[Epoch 6] Unfreezing full model for fine-tuning...")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # Train
    model.train()
    tr_loss, tr_correct, tr_total = 0, 0, 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{NUM_EPOCHS} [train]", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        tr_loss    += loss.item() * imgs.size(0)
        tr_correct += (out.argmax(1) == labels).sum().item()
        tr_total   += imgs.size(0)

    # Validate
    model.eval()
    vl_correct, vl_total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out = model(imgs)
            vl_correct += (out.argmax(1) == labels).sum().item()
            vl_total   += imgs.size(0)

    tr_acc = tr_correct / tr_total
    vl_acc = vl_correct / vl_total if vl_total > 0 else 0
    scheduler.step()

    flag = ""
    if vl_acc > best_acc:
        best_acc     = vl_acc
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(best_weights, os.path.join(OUTPUT_DIR, "tiger_lion_best.pth"))
        flag = " ← best"

    print(f"Epoch {epoch:02d}/{NUM_EPOCHS}  "
          f"train_acc={tr_acc:.3f}  val_acc={vl_acc:.3f}{flag}")

# ─── SAVE FINAL MODEL + METADATA ──────────────────────────────────────────
meta = {
    "class_names" : CLASS_NAMES,
    "image_size"  : IMAGE_SIZE,
    "best_val_acc": round(best_acc, 4),
    "model"       : "mobilenet_v3_small",
}
with open(os.path.join(OUTPUT_DIR, "model_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n Best val accuracy : {best_acc:.3f}")
print(f" Model saved to   : {OUTPUT_DIR}\\tiger_lion_best.pth")
print("\nNow run STEP 3 — python step3_detect.py")
