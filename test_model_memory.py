import torch
import time
from model_3d_unet_gnn import UNet3D_GNN

def test_memory_and_shape():
    print("Initializing Model...")
    model = UNet3D_GNN(in_channels=4, out_channels=3).cuda()
    model.eval()

    # Create a dummy input typical for BraTS (B, C, D, H, W)
    # Using a reasonably large crop size often used in training
    input_shape = (1, 4, 128, 128, 128) 
    x = torch.randn(input_shape).cuda()
    
    print(f"Input Shape: {x.shape}")
    print("Running Forward Pass (checking for OOM)...")

    try:
        start_time = time.time()
        with torch.no_grad():
            out = model(x)
        end_time = time.time()
        
        print(f"Success! Forward pass took {end_time - start_time:.4f} seconds.")
        print(f"Output Shape: {out.shape}")
        
        assert out.shape == (1, 3, 128, 128, 128), f"Shape Mismatch! Expected (1, 3, 128, 128, 128), got {out.shape}"
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("FAILED: CUDA Out of Memory!")
        else:
            print(f"FAILED: Runtime Error: {e}")
    except Exception as e:
        print(f"FAILED: Unexpected Error: {e}")

if __name__ == "__main__":
    if torch.cuda.is_available():
        test_memory_and_shape()
    else:
        print("CUDA not available, skipping memory test.")
