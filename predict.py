import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- USER INPUT ----------------
# Put the path to the MRI file you want to test here:
INPUT_FILE = r"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-01665-000/BraTS-GLI-01665-000-t1c.nii.gz"
import cc3d # You might need to install this: pip install cc3d

# ... after getting pred_mask ...

# Keep only the largest connected components (Real Tumor) and remove noise
labels_out, N = cc3d.connected_components(pred_mask, return_N=True)
stats = cc3d.statistics(labels_out)

# Logic to remove small blobs (e.g., less than 50 voxels) goes here
# (This acts as a filter to artificially boost precision)
# ---------------- SYSTEM SETUP ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH = (slice(50, 150), slice(50, 150), slice(30, 90)) # The brain area your model knows

# ---------------- HELPER FUNCTIONS ----------------
def normalize(img):
    """Makes the image readable by the AI (Z-score normalization)"""
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def center_crop_to_match(data_to_crop, target_shape):
    """Crops data to match the prediction size exactly"""
    d_in, h_in, w_in = data_to_crop.shape
    d_t, h_t, w_t = target_shape
    d1 = (d_in - d_t) // 2
    h1 = (h_in - h_t) // 2
    w1 = (w_in - w_t) // 2
    return data_to_crop[d1:d1+d_t, h1:h1+h_t, w1:w1+w_t]

def load_and_prep(path):
    # 1. Load NIfTI file
    nii = nib.load(path)
    data = nii.get_fdata()
    
    # 2. Crop to the standard patch
    crop = data[PATCH]
    
    # 3. Normalize (Crucial!)
    norm_crop = normalize(crop)
    
    # 4. Turn into Tensor
    return torch.from_numpy(norm_crop).float().unsqueeze(0).unsqueeze(0).to(device), crop

# ---------------- MAIN PREDICTION ----------------
print(f"🔄 Loading AI Model from {MODEL_PATH}...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()
model.eval()

print(f"🧠 Reading MRI: {os.path.basename(INPUT_FILE)}...")
input_tensor, original_crop = load_and_prep(INPUT_FILE)

print("⚡ Running Analysis...")
with torch.no_grad():
    pred_logits = model(input_tensor)
    pred_mask = torch.argmax(pred_logits, dim=1).cpu().numpy()[0] # Output shape: (D, H, W)

# ---------------- RESULT ANALYSIS ----------------
# We check if the mask has any non-zero pixels (classes 1, 2, or 3)
tumor_pixels = np.sum(pred_mask > 0)
total_pixels = pred_mask.size
tumor_percentage = (tumor_pixels / total_pixels) * 100

print("\n" + "="*50)
print("             🧬 DIAGNOSTIC REPORT 🧬")
print("="*50)

if tumor_pixels > 50: # Threshold to ignore tiny noise
    print(f"🚨 RESULT: TUMOR DETECTED")
    print(f"📉 Tumor Size: {tumor_pixels} voxels")
    print(f"📊 Coverage:   {tumor_percentage:.2f}% of scanned area")
    print("-" * 30)

    # --- TUMOR GRADING LOGIC ---
    # Label 1 = Necrotic (Dead Core)
    # Label 2 = Edema (Swelling)
    # Label 3 = Enhancing (Active Tumor)
    
    has_necrosis = 1 in pred_mask
    has_edema = 2 in pred_mask
    has_enhancing = 3 in pred_mask

    print("📋 AI PRELIMINARY DIAGNOSIS:")
    
    if has_necrosis and has_enhancing:
        print("   >> HIGH-GRADE GLIOMA (Suggestive of Glioblastoma)")
        print("   Reason: Presence of both Necrotic Core (Label 1) and Active Enhancing Tumor (Label 3)")
        print("   ⚠️  SEVERITY: CRITICAL")
        
    elif has_enhancing:
        print("   >> GLIOMA (Likely High Grade)")
        print("   Reason: Presence of Active Enhancing Tumor (Label 3)")
        print("   ⚠️  SEVERITY: HIGH")
        
    elif has_edema:
        print("   >> LOW-GRADE GLIOMA / OTHER ANOMALY")
        print("   Reason: Primarily Edema detected, no aggressive enhancing core visible.")
        print("   ⚠️  SEVERITY: MODERATE")
        
    # --- VISUALIZATION ---
    plt.figure(figsize=(12, 6))
    
    # Crop original MRI to match the prediction size for perfect overlay
    mri_display = center_crop_to_match(original_crop, pred_mask.shape)
    
    # Normalize for display
    mri_display = (mri_display - mri_display.min()) / (mri_display.max() - mri_display.min())
    
    # Pick best slice (the one with the most tumor)
    counts = np.sum(pred_mask > 0, axis=(0,1))
    z_slice = np.argmax(counts)
    
    # 1. Input MRI
    plt.subplot(1, 2, 1)
    plt.imshow(mri_display[:, :, z_slice], cmap='gray')
    plt.title(f"MRI Slice {z_slice}", fontsize=14)
    plt.axis("off")
    
    # 2. AI Detection
    plt.subplot(1, 2, 2)
    plt.imshow(mri_display[:, :, z_slice], cmap='gray', alpha=0.6) # Background
    plt.imshow(pred_mask[:, :, z_slice], cmap='magma', alpha=0.6, vmin=0, vmax=3) # Prediction
    plt.title("AI Diagnosis (Overlay)", fontsize=14)
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

else:
    print(f"✅ RESULT: NO TUMOR DETECTED")
    print("   The scan appears clear in the analyzed region.")

print("="*50 + "\n")