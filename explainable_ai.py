import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from model_3d_unet_gnn import UNet3D_GNN

# ================= CONFIG =================
CASE_FOLDER = r"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-01665-000"
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH = (slice(40,168), slice(40,168), slice(20,148))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def normalize(x):
    x = x.astype(np.float32)
    m = x > 0
    if m.sum() > 0:
        x[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-8)
    return x

def load_t1c(folder):
    file = [f for f in os.listdir(folder) if f.endswith("-t1c.nii.gz")][0]
    img = nib.load(os.path.join(folder, file)).get_fdata()[PATCH]
    return normalize(img)

# ================= LOAD MODEL =================
print("🔄 Loading trained 1-channel model...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ================= LOAD INPUT =================
print("🧠 Loading MRI (T1c only)...")
img = load_t1c(CASE_FOLDER)
x = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)
x.requires_grad = True

# ============================================================
# 🧠 PART 1 — GRAD-CAM (Where model looked)
# ============================================================
activations = []
gradients = []

def forward_hook(module, inp, out):
    activations.append(out)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# Hook into bottleneck
target_layer = model.bottleneck.conv[-2]
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

print("🎯 Computing Grad-CAM...")
output = model(x)
target_class = 3  # Enhancing tumor
score = output[0, target_class].sum()
score.backward()

act = activations[0]
grad = gradients[0]

weights = grad.mean(dim=(2,3,4), keepdim=True)
cam = torch.relu((weights * act).sum(dim=1))

cam = cam.squeeze().detach().cpu().numpy()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# ============================================================
# 🔥 PART 2 — MC DROPOUT UNCERTAINTY
# ============================================================
def enable_dropout(m):
    if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout3d)):
        m.train()

def mc_dropout_predict(model, x, T=20):
    model.eval()
    model.apply(enable_dropout)

    preds = []
    with torch.no_grad():
        for _ in range(T):
            preds.append(torch.softmax(model(x), dim=1))

    preds = torch.stack(preds)
    mean_prob = preds.mean(dim=0)
    entropy = -torch.sum(mean_prob * torch.log(mean_prob + 1e-8), dim=1)
    return entropy.squeeze().cpu().numpy()

print("🔥 Computing Uncertainty...")
uncertainty = mc_dropout_predict(model, x)

# ============================================================
# 🎨 VISUALIZATION
# ============================================================
slice_idx = cam.shape[0] // 2
mri_slice = img[slice_idx]

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(mri_slice, cmap='gray')
plt.title("MRI (T1c)")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(mri_slice, cmap='gray')
plt.imshow(cam[slice_idx], cmap='jet', alpha=0.5)
plt.title("Grad-CAM (Where AI Looked)")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(mri_slice, cmap='gray')
plt.imshow(uncertainty[slice_idx], cmap='hot', alpha=0.5)
plt.title("Uncertainty (Where AI Is Unsure)")
plt.axis("off")

plt.tight_layout()
plt.show()

print("✅ Explainable AI complete.")
