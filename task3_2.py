import argparse
import torch
import cv2
import numpy as np
import timm
import os
import json

from load_data import CropData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10

def generate_vit_attention_map(model, dataset, img_idx, device, output_path_cam, output_path_orig=None):
    """Extracts and visualizes raw self-attention from the final ViT block."""
    input_tensor, true_label = dataset[img_idx]
    print(f"-> Processing index {img_idx} (True Label: {true_label.item()})")
    
    input_tensor = input_tensor.unsqueeze(0).to(device)

    # 1. Setup the Hook to capture attention weights
    attention_maps = []
    
    def get_attention_hook(module, input, output):
        # We manually calculate the attention map here to bypass PyTorch SDPA optimizations 
        x = input[0]
        B, N, C = x.shape
        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        # Q * K^T / sqrt(d)
        attn = (q * module.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        
        attention_maps.append(attn.detach().cpu())

    # Attach hook to the main Attention module
    hook_handle = model.blocks[-1].attn.register_forward_hook(get_attention_hook)

    # 2. Run the forward pass
    with torch.no_grad():
        _ = model(input_tensor)
        
    hook_handle.remove()

    # 3. Process the Attention Matrix
    attn = attention_maps[0]                     # Shape: [1, Heads, 197, 197]
    attn_avg = torch.mean(attn, dim=1)           # Average across heads -> [1, 197, 197]
    
    # Get how the [CLS] token (idx 0) attends to the spatial patches (idx 1 to 196)
    cls_attention = attn_avg[0, 0, 1:]           # Shape: [196]
    
    # Reshape the 196 tokens back into a 14x14 spatial grid
    spatial_attention = cls_attention.reshape(14, 14).numpy()

    # 4. Normalize the attention map for visualization
    spatial_attention = (spatial_attention - spatial_attention.min()) / (spatial_attention.max() - spatial_attention.min() + 1e-8)
    attention_resized = cv2.resize(spatial_attention, (224, 224))

    # 5. Denormalize the original input image
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    rgb_img_float = input_tensor.squeeze().cpu().numpy()
    rgb_img_float = np.moveaxis(rgb_img_float, 0, -1)
    rgb_img_float = (rgb_img_float * std) + mean
    rgb_img_float = np.clip(rgb_img_float, 0, 1)

    # Save the original denormalized image
    if output_path_orig and not os.path.exists(output_path_orig):
        orig_img_uint8 = (rgb_img_float * 255).astype(np.uint8)
        orig_img_bgr = cv2.cvtColor(orig_img_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path_orig, orig_img_bgr)
        print(f"   Saved original to {output_path_orig}")

    # 6. Apply Colormap and Blend
    heatmap = np.uint8(255 * attention_resized)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    
    rgb_img_bgr = cv2.cvtColor(np.float32(rgb_img_float), cv2.COLOR_RGB2BGR)
    
    # Blend: 60% heatmap, 40% original image
    cam_result = heatmap * 0.6 + rgb_img_bgr * 0.4
    cam_result = cam_result / np.max(cam_result)
    cam_result = np.uint8(255 * cam_result)

    cv2.imwrite(output_path_cam, cam_result)
    print(f"   Saved Attention Map to {output_path_cam}")

def main():
    np.random.seed(42)

    parser = argparse.ArgumentParser(description="Generate Attention Maps for ViT (Task 3.2)")
    parser.add_argument('--weights_path', type=str, required=True, help="Path to .pth model weights")
    parser.add_argument('--img_dir', type=str, default="./A3_Dataset")
    # CHANGED: Default is now test.csv to match the assignment requirements
    parser.add_argument('--csv_path', type=str, default="./A3_Dataset/test.csv")
    parser.add_argument('--img_idx', type=int, default=None)
    parser.add_argument('--output_path', type=str, default="visualizations/attention_map.png")
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Load label map to get class names
    label_map_path = os.path.join(args.img_dir, "label_map.json")
    try:
        with open(label_map_path, 'r') as f:
            label_map = json.load(f)
        idx_to_class = {v: k for k, v in label_map.items()}
    except FileNotFoundError:
        print(f"Warning: {label_map_path} not found. Falling back to numerical indices.")
        idx_to_class = {i: f"class_{i}" for i in range(NUM_CLASSES)}

    print("Loading dataset...")
    dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.csv_path)

    print("Loading DeiT-3 model...")
    model = timm.create_model('deit3_small_patch16_224.fb_in1k', pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(args.weights_path, map_location=device))
    model = model.to(device)
    model.eval()

    base_path, ext = os.path.splitext(args.output_path)

    if args.img_idx is not None:
        if args.img_idx >= len(dataset):
            raise IndexError(f"img_idx {args.img_idx} is out of bounds.")
        
        out_path_orig = f"{base_path}_original{ext}"
        generate_vit_attention_map(model, dataset, args.img_idx, device, args.output_path, out_path_orig)
    else:
        print("No img_idx provided. Generating attention maps for 1 random image per class...")
        df = dataset.df
        
        for c in range(NUM_CLASSES):
            class_indices = df.index[df['Label'] == c].tolist()
            if not class_indices:
                continue
                
            random_idx = np.random.choice(class_indices)
            class_name = idx_to_class.get(c, f"class_{c}")
            
            out_path_cam = f"{base_path}_deit3_{class_name}{ext}"
            out_path_orig = f"{base_path}_original_{class_name}{ext}"
            
            generate_vit_attention_map(model, dataset, random_idx, device, out_path_cam, out_path_orig)

if __name__ == "__main__":
    main()