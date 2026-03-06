import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- CONFIGURATION ----------------
CASE = "BraTS-GLI-01665-000"
DATA_DIR = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH_SLICE = (slice(50, 150), slice(50, 150), slice(30, 90))
MC_SAMPLES = 8  # Number of Monte Carlo passes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Visualizing Case: {CASE} on {device}")

# ---------------- HELPER FUNCTIONS ----------------

def normalize(img):
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def center_crop_to_match(data_to_crop, target_shape):
    d_in, h_in, w_in = data_to_crop.shape
    d_t, h_t, w_t = target_shape
    d1 = (d_in - d_t) // 2
    h1 = (h_in - h_t) // 2
    w1 = (w_in - w_t) // 2
    return data_to_crop[d1:d1+d_t, h1:h1+h_t, w1:w1+w_t]

def enable_dropout(m):
    if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout3d)):
        m.train()

def mc_dropout_predict(model, x, T=8):
    model.eval()
    model.apply(enable_dropout)
    preds = []
    with torch.no_grad():
        for _ in range(T):
            preds.append(torch.softmax(model(x), dim=1))
    preds = torch.stack(preds)  # [T, B, C, D, H, W]
    mean_pred = preds.mean(dim=0)
    uncertainty = preds.var(dim=0)  # voxel-wise uncertainty
    return mean_pred, uncertainty

# ---------------- 1. LOAD DATA ----------------

t1c_path = os.path.join(DATA_DIR, CASE, f"{CASE}-t1c.nii.gz")
seg_path = os.path.join(DATA_DIR, CASE, f"{CASE}-seg.nii.gz")

print("   Loading MRI and Ground Truth...")
img_full = nib.load(t1c_path).get_fdata()
mask_full = nib.load(seg_path).get_fdata()

# ---------------- 2. LOAD MODEL ----------------

print("   Loading Model...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

# ---------------- 3. PREPARE INPUT ----------------

img_patch_raw = img_full[PATCH_SLICE]
mask_patch_raw = mask_full[PATCH_SLICE]
img_patch_norm = normalize(img_patch_raw.copy())

x = torch.from_numpy(img_patch_norm).float().unsqueeze(0).unsqueeze(0).to(device)

# ---------------- 4. RUN MC DROPOUT INFERENCE ----------------

print("🧠 Running MC Dropout Inference...")
mean_pred, uncertainty = mc_dropout_predict(model, x, T=MC_SAMPLES)

pred_labels = torch.argmax(mean_pred, dim=1).cpu().numpy()[0]
uncertainty = uncertainty.mean(dim=1).cpu().numpy()[0]  # Average over classes

print("   Prediction shape:", pred_labels.shape)
print("   Uncertainty shape:", uncertainty.shape)
print("   Mean Scan Uncertainty:", float(uncertainty.mean()))

# ---------------- 5. ALIGN DATA ----------------

target_shape = pred_labels.shape

mri_display = center_crop_to_match(img_patch_raw, target_shape)
gt_display = center_crop_to_match(mask_patch_raw, target_shape)
unc_display = uncertainty
pred_display = pred_labels

mri_display_norm = (mri_display - mri_display.min()) / (mri_display.max() - mri_display.min())

slice_idx = target_shape[0] // 2
mri_slice = mri_display_norm[slice_idx]
pred_slice = pred_display[slice_idx]
gt_slice = gt_display[slice_idx]
unc_slice = unc_display[slice_idx]

# ---------------- 6. CREATE OUTLINE ----------------

tumor_mask = pred_slice > 0
eroded_mask = ndimage.binary_erosion(tumor_mask, iterations=1)
outline = tumor_mask ^ eroded_mask
outline_rgba = np.zeros((*mri_slice.shape, 4))
outline_rgba[outline] = [1, 0, 0, 1]

# ---------------- 7. VISUALIZATION ----------------

print("🎨 Generating Visualization...")

plt.figure(figsize=(24, 6))

# MRI
plt.subplot(1, 5, 1)
plt.imshow(mri_slice, cmap="gray")
plt.title("MRI Scan", fontsize=14)
plt.axis("off")

# Ground Truth
plt.subplot(1, 5, 2)
plt.imshow(mri_slice, cmap="gray", alpha=0.6)
plt.imshow(gt_slice, cmap="jet", alpha=0.5, vmin=0, vmax=3)
plt.title("Ground Truth", fontsize=14)
plt.axis("off")

# Prediction
plt.subplot(1, 5, 3)
plt.imshow(mri_slice, cmap="gray")
plt.imshow(pred_slice, cmap="magma", alpha=0.6, vmin=0, vmax=3)
plt.imshow(outline_rgba)
plt.title("Prediction + Outline", fontsize=14)
plt.axis("off")

# Uncertainty
plt.subplot(1, 5, 4)
plt.imshow(mri_slice, cmap="gray", alpha=0.4)
plt.imshow(unc_slice, cmap="hot", alpha=0.7)
plt.colorbar(fraction=0.046)
plt.title("Uncertainty Map", fontsize=14)
plt.axis("off")

# Zoomed Tumor
plt.subplot(1, 5, 5)
y_indices, x_indices = np.where(tumor_mask)
if len(y_indices) > 0:
    y_center, x_center = int(np.mean(y_indices)), int(np.mean(x_indices))
else:
    y_center, x_center = mri_slice.shape[0] // 2, mri_slice.shape[1] // 2

zoom_size = 25
y_min, y_max = max(0, y_center - zoom_size), min(mri_slice.shape[0], y_center + zoom_size)
x_min, x_max = max(0, x_center - zoom_size), min(mri_slice.shape[1], x_center + zoom_size)

plt.imshow(mri_slice[y_min:y_max, x_min:x_max], cmap="gray")
plt.imshow(pred_slice[y_min:y_max, x_min:x_max], cmap="magma", alpha=0.6, vmin=0, vmax=3)
plt.imshow(outline_rgba[y_min:y_max, x_min:x_max])
plt.title("Zoomed Tumor Area", fontsize=14)
plt.axis("off")

plt.tight_layout()
plt.show()

print("✅ Visualization Complete!")
