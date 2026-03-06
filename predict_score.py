import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label
from model_3d_unet_gnn import UNet3D_GNN

# ======================================================
# USER CONFIG
# ======================================================
CASE_FOLDER = r"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-01665-000"
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH = (slice(40,168), slice(40,168), slice(20,148))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================================
# HELPERS
# ======================================================
def normalize(img):
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        img[mask] = (img[mask] - img[mask].mean()) / (img[mask].std() + 1e-8)
    return img

def fix_labels(mask):
    mask = mask.astype(np.int64)
    mask[mask == 4] = 3
    mask[~np.isin(mask, [0,1,2,3])] = 0
    return mask

def keep_largest_cc(binary_mask):
    labeled, num = label(binary_mask)
    if num == 0:
        return binary_mask
    sizes = [(labeled == i).sum() for i in range(1, num+1)]
    largest = np.argmax(sizes) + 1
    return (labeled == largest)

def dice(a, b):
    inter = np.logical_and(a, b).sum()
    union = a.sum() + b.sum()
    return (2 * inter + 1e-5) / (union + 1e-5)

def brats_dice(pred, gt):
    wt_p = pred > 0
    wt_g = gt > 0

    tc_p = np.logical_or(pred == 1, pred == 3)
    tc_g = np.logical_or(gt == 1, gt == 3)

    et_p = pred == 3
    et_g = gt == 3

    return {
        "WT": dice(wt_p, wt_g),
        "TC": dice(tc_p, tc_g),
        "ET": dice(et_p, et_g)
    }

# ======================================================
# LOAD MODEL
# ======================================================
print("🔄 Loading model...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ======================================================
# LOAD MRI (T1c)
# ======================================================
print("🧠 Loading MRI...")
t1c_file = [f for f in os.listdir(CASE_FOLDER) if f.endswith("-t1c.nii.gz")][0]
img = nib.load(os.path.join(CASE_FOLDER, t1c_file)).get_fdata()[PATCH]
img = normalize(img)

input_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)

# ======================================================
# PREDICTION (with tumor bias)
# ======================================================
print("⚡ Running prediction...")
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)

    # bias tumor classes slightly
    probs[:, 1:] *= 1.15

    pred = torch.argmax(probs, dim=1).cpu().numpy()[0]

# ======================================================
# POST-PROCESSING (remove false positives)
# ======================================================
wt = pred > 0
wt_clean = keep_largest_cc(wt)
pred[~wt_clean] = 0

# ======================================================
# LOAD GROUND TRUTH
# ======================================================
seg_file = [f for f in os.listdir(CASE_FOLDER) if f.endswith("-seg.nii.gz")][0]
gt = nib.load(os.path.join(CASE_FOLDER, seg_file)).get_fdata()[PATCH]
gt = fix_labels(gt)

# ensure same shape
pred = pred[:gt.shape[0], :gt.shape[1], :gt.shape[2]]

# ======================================================
# SCORING (BraTS standard)
# ======================================================
scores = brats_dice(pred, gt)

print("\n" + "="*55)
print("🎯 BraTS SEGMENTATION REPORT")
print("="*55)
for k, v in scores.items():
    print(f"{k} Dice: {v*100:.2f}%")

mean_dice = np.mean(list(scores.values())) * 100
print("-"*55)
print(f"Mean Dice: {mean_dice:.2f}%")

if mean_dice > 80:
    print("🌟 RATING: EXCELLENT")
elif mean_dice > 60:
    print("✅ RATING: GOOD")
else:
    print("⚠️ RATING: NEEDS IMPROVEMENT")

# ======================================================
# VISUALIZATION
# ======================================================
z = np.argmax(np.sum(gt > 0, axis=(0,1)))

plt.figure(figsize=(12,5))

plt.subplot(1,3,1)
plt.imshow(gt[:,:,z], cmap="jet", vmin=0, vmax=3)
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(pred[:,:,z], cmap="magma", vmin=0, vmax=3)
plt.title("Prediction")
plt.axis("off")

plt.subplot(1,3,3)
overlay = np.zeros((*pred.shape, 3))
overlay[(pred == gt) & (gt > 0)] = [0,1,0]
overlay[(pred != gt) & ((pred > 0) | (gt > 0))] = [1,0,0]

plt.imshow(overlay[:,:,z])
plt.title("Green=Correct | Red=Wrong")
plt.axis("off")

plt.tight_layout()
plt.show()

print("="*55)
