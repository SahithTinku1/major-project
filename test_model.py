# import torch
# import nibabel as nib
# import numpy as np
# from model_3d_unet_gnn import UNet3D_GNN

# # ---------------- SETUP ----------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("✅ Using device:", device)

# # Define the exact same patch used in training
# PATCH = (slice(50, 150), slice(50, 150), slice(30, 90))

# # ---------------- UTILS ----------------
# def normalize(img):
#     """
#     Must match the training normalization exactly!
#     """
#     img = img.astype(np.float32)
#     mask = img > 0
#     if mask.sum() > 0:
#         m = img[mask].mean()
#         s = img[mask].std()
#         img[mask] = (img[mask] - m) / (s + 1e-8)
#     return img

# def fix_labels(mask):
#     mask = mask.astype(np.int64)
#     mask[mask == 4] = 3
#     mask = np.clip(mask, 0, 3)
#     return mask

# def compute_dice_score(pred_mask, gt_mask, num_classes=4):
#     """
#     Calculate Dice score per class and average them (ignoring background if needed)
#     """
#     dice_scores = []
#     # Starting from 1 to skip background (class 0) usually, 
#     # but let's check all classes first.
#     for cls in range(1, num_classes): 
#         p = (pred_mask == cls).float()
#         g = (gt_mask == cls).float()
        
#         intersection = (p * g).sum()
#         union = p.sum() + g.sum()
        
#         if union == 0:
#             score = 1.0 # If both empty, perfect match
#         else:
#             score = (2.0 * intersection) / (union + 1e-6)
        
#         dice_scores.append(score.item())
#         print(f"   Class {cls} Dice: {score.item():.4f}")
    
#     return np.mean(dice_scores)

# def center_crop_to_shape(data, target_shape):
#     """
#     Center crops data to match target_shape (D, H, W)
#     """
#     _, _, d_t, h_t, w_t = target_shape
#     _, d_in, h_in, w_in = data.shape
    
#     d1 = (d_in - d_t) // 2
#     h1 = (h_in - h_t) // 2
#     w1 = (w_in - w_t) // 2
    
#     return data[:, d1:d1+d_t, h1:h1+h_t, w1:w1+w_t]

# # ---------------- MAIN ----------------

# # 1. Load Model
# model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
# try:
#     model.load_state_dict(torch.load("unet3d_brats_gnn.pth", map_location=device))
#     print("✅ Model weights loaded.")
# except Exception as e:
#     print(f"❌ Error loading weights: {e}")
#     exit()

# model.eval()

# # 2. Load Data
# CASE = "BraTS-GLI-01665-000"
# DATA_ROOT = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData" # Update if needed
# t1c_path = f"{DATA_ROOT}/{CASE}/{CASE}-t1c.nii.gz"
# seg_path = f"{DATA_ROOT}/{CASE}/{CASE}-seg.nii.gz"

# print(f"Loading {CASE}...")
# img = nib.load(t1c_path).get_fdata()
# mask = nib.load(seg_path).get_fdata()

# # 3. Preprocessing (CRITICAL STEP)
# d, h, w = PATCH
# img_crop = img[d, h, w]
# mask_crop = mask[d, h, w]

# # FIX 1: Apply Normalization
# img_crop = normalize(img_crop)
# mask_crop = fix_labels(mask_crop)

# # Prepare tensors
# x = torch.tensor(img_crop, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
# y = torch.tensor(mask_crop, dtype=torch.long).unsqueeze(0).to(device)

# # 4. Prediction
# print("🧠 Running prediction...")
# with torch.no_grad():
#     pred_logits = model(x) # (1, 4, D, H, W)

# # 5. Handle shapes (Center Crop logic)
# # Even if shapes match, this is safer than top-left slicing
# if pred_logits.shape[2:] != y.shape[1:]:
#     print(f"⚠️ Adjusting shapes: Pred {pred_logits.shape} vs GT {y.shape}")
#     y = center_crop_to_shape(y, pred_logits.shape)

# pred_labels = torch.argmax(pred_logits, dim=1) # (1, D, H, W)

# # 6. Calculate Metrics
# # Check if we are predicting anything at all
# unique_preds = torch.unique(pred_labels)
# print(f"🔍 Predicted unique labels: {unique_preds.cpu().numpy()}")

# dice = compute_dice_score(pred_labels, y, num_classes=4)
# print(f"\n✅ Average Dice Score (Tumor Regions): {dice:.4f}")

# # 7. Save
# out_np = pred_labels.cpu().numpy()[0].astype(np.uint8)
# nib.save(nib.Nifti1Image(out_np, affine=np.eye(4)), "pred_output.nii.gz")
# print("✅ Saved prediction as pred_output.nii.gz")
import torch
import nibabel as nib
import numpy as np
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- CONFIG ----------------
CASE = "BraTS-GLI-01665-000"
DATA_DIR = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
PATCH = (slice(50, 150), slice(50, 150), slice(30, 90))
NUM_CLASSES = 4
MODEL_PATH = "unet3d_brats_gnn.pth"

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# ---------------- UTILS ----------------
def normalize(img):
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def fix_labels(mask):
    mask = mask.astype(np.int64)
    mask[mask == 4] = 3
    mask[~np.isin(mask, [0, 1, 2, 3])] = 0
    return mask

# ---------------- LOAD MODEL ----------------
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Model loaded")

# ---------------- LOAD DATA ----------------
t1c_path = f"{DATA_DIR}/{CASE}/{CASE}-t1c.nii.gz"
seg_path = f"{DATA_DIR}/{CASE}/{CASE}-seg.nii.gz"

img = nib.load(t1c_path).get_fdata()
gt  = nib.load(seg_path).get_fdata()

# apply SAME crop as training
d, h, w = PATCH
img = img[d, h, w]
gt  = gt[d, h, w]

# preprocess
img = normalize(img)
gt  = fix_labels(gt)

# to tensor
x = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)
y = torch.from_numpy(gt).long().unsqueeze(0).to(device)

# ---------------- INFERENCE ----------------
print("🧠 Running inference...")
with torch.no_grad():
    pred = model(x)

# match shapes safely
_, _, Dp, Hp, Wp = pred.shape
y = y[:, :Dp, :Hp, :Wp]

pred_labels = torch.argmax(pred, dim=1)

# ---------------- METRICS ----------------
acc = (pred_labels == y).float().mean()
print(f"✅ Pixel Accuracy: {acc.item() * 100:.2f}%")

print("🔍 Unique predicted labels:", torch.unique(pred_labels).cpu().numpy())

# ---------------- SAVE ----------------
out_np = pred_labels.cpu().numpy()[0].astype(np.uint8)
nib.save(nib.Nifti1Image(out_np, affine=np.eye(4)), "pred_output.nii.gz")
print("✅ Saved prediction as pred_output.nii.gz")

import matplotlib.pyplot as plt

# convert to numpy
img_np = img
gt_np = gt
pred_np = pred_labels.cpu().numpy()[0]

D, H, W = pred_np.shape
mid_d, mid_h, mid_w = D//2, H//2, W//2

plt.figure(figsize=(18, 12))

# -------- AXIAL --------
plt.subplot(3, 3, 1)
plt.title("Axial T1c")
plt.imshow(img_np[mid_d], cmap="gray")
plt.axis("off")

plt.subplot(3, 3, 2)
plt.title("Axial Prediction")
plt.imshow(pred_np[mid_d], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

plt.subplot(3, 3, 3)
plt.title("Axial GT")
plt.imshow(gt_np[mid_d], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

# -------- CORONAL --------
plt.subplot(3, 3, 4)
plt.title("Coronal T1c")
plt.imshow(img_np[:, mid_h, :], cmap="gray")
plt.axis("off")

plt.subplot(3, 3, 5)
plt.title("Coronal Prediction")
plt.imshow(pred_np[:, mid_h, :], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

plt.subplot(3, 3, 6)
plt.title("Coronal GT")
plt.imshow(gt_np[:, mid_h, :], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

# -------- SAGITTAL --------
plt.subplot(3, 3, 7)
plt.title("Sagittal T1c")
plt.imshow(img_np[:, :, mid_w], cmap="gray")
plt.axis("off")

plt.subplot(3, 3, 8)
plt.title("Sagittal Prediction")
plt.imshow(pred_np[:, :, mid_w], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

plt.subplot(3, 3, 9)
plt.title("Sagittal GT")
plt.imshow(gt_np[:, :, mid_w], cmap="jet", vmin=0, vmax=3)
plt.axis("off")

plt.tight_layout()
plt.show()
