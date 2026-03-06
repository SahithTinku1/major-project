import os
import torch
import nibabel as nib
import numpy as np
import torch.nn.functional as F
from model_3d_unet_gnn import UNet3D_GNN

# =====================================================
# CONFIG (BraTS official)
# =====================================================
DATA_DIR = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
PATCH = (slice(40,168), slice(40,168), slice(20,148))

EPOCHS = 50
LR = 1e-4
MAX_TRAIN_CASES = 120
MAX_VAL_CASES = 30
NUM_CLASSES = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Device:", device)

# =====================================================
# DISCOVER CASES (BraTS-style)
# =====================================================
cases = sorted([
    c for c in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, c)) and c.startswith("BraTS")
])

split = int(0.9 * len(cases))
train_cases = cases[:split]
val_cases   = cases[split:]

print(f"✅ Found {len(cases)} cases")

# =====================================================
# HELPERS (BraTS compliant)
# =====================================================
def normalize(volume):
    volume = volume.astype(np.float32)
    mask = volume > 0
    if mask.sum() > 0:
        volume[mask] = (volume[mask] - volume[mask].mean()) / (volume[mask].std() + 1e-8)
    return volume


def load_multimodal_case(case):
    """
    Loads T1, T1c, T2, FLAIR exactly as provided by BraTS.
    Skips case if ANY modality is missing.
    """
    modalities = ["t1", "t1c", "t2", "flair"]
    volumes = []

    for m in modalities:
        path = os.path.join(DATA_DIR, case, f"{case}-{m}.nii.gz")
        if not os.path.exists(path):
            return None  # ❌ incomplete case

        vol = nib.load(path).get_fdata()[PATCH]
        volumes.append(normalize(vol))

    return np.stack(volumes, axis=0)  # (4, D, H, W)


def load_segmentation(case):
    seg_path = os.path.join(DATA_DIR, case, f"{case}-seg.nii.gz")
    if not os.path.exists(seg_path):
        return None

    seg = nib.load(seg_path).get_fdata()[PATCH]
    seg = seg.astype(np.int64)
    seg[seg == 4] = 3
    seg[~np.isin(seg, [0, 1, 2, 3])] = 0
    return seg


def dice_loss(pred, target):
    smooth = 1e-5
    pred = torch.softmax(pred, dim=1)
    target_oh = F.one_hot(target, NUM_CLASSES).permute(0,4,1,2,3).float()

    inter = (pred * target_oh).sum(dim=(2,3,4))
    union = pred.sum(dim=(2,3,4)) + target_oh.sum(dim=(2,3,4))

    return 1 - ((2 * inter + smooth) / (union + smooth)).mean()


def combined_loss(pred, target):
    return F.cross_entropy(pred, target) + dice_loss(pred, target)


# =====================================================
# MODEL (BraTS multi-modal)
# =====================================================
model = UNet3D_GNN(
    in_channels=4,      # 🔥 official BraTS multi-modal
    base_channels=32,
    out_channels=NUM_CLASSES
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)

print("✅ Model initialized (BraTS multi-modal)")

# =====================================================
# TRAINING LOOP
# =====================================================
for epoch in range(EPOCHS):
    print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")
    model.train()
    np.random.shuffle(train_cases)

    train_loss = 0.0
    used = 0

    for case in train_cases:
        x = load_multimodal_case(case)
        y = load_segmentation(case)

        if x is None or y is None:
            continue

        x = torch.from_numpy(x).float().unsqueeze(0).to(device)
        y = torch.from_numpy(y).long().unsqueeze(0).to(device)

        optimizer.zero_grad()
        pred = model(x)

        _, _, Dp, Hp, Wp = pred.shape
        y = y[:, :Dp, :Hp, :Wp]

        loss = combined_loss(pred, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        used += 1

        if used >= MAX_TRAIN_CASES:
            break

    print(f"📉 Train Loss: {train_loss/max(1,used):.4f}")

    # ---------------- VALIDATION ----------------
    model.eval()
    dices = []

    with torch.no_grad():
        for case in val_cases:
            x = load_multimodal_case(case)
            y = load_segmentation(case)

            if x is None or y is None:
                continue

            x = torch.from_numpy(x).float().unsqueeze(0).to(device)
            y = torch.from_numpy(y).long().unsqueeze(0).to(device)

            pred = model(x)
            pred_lbl = torch.argmax(pred, dim=1)

            inter = ((pred_lbl > 0) & (y > 0)).sum().float()
            union = (pred_lbl > 0).sum() + (y > 0).sum()
            dices.append(((2*inter+1e-5)/(union+1e-5)).item())

            if len(dices) >= MAX_VAL_CASES:
                break

    val_dice = float(np.mean(dices)) if dices else 0.0
    print(f"🏆 Val Dice: {val_dice:.4f}")

    scheduler.step(val_dice)
    torch.save(model.state_dict(), "unet3d_brats_multimodal_official.pth")
    print("💾 Model saved")

print("\n✅ BraTS OFFICIAL multi-modal training complete")
