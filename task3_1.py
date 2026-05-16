import argparse
import torch
import cv2
import numpy as np
import os
import json

from load_data import CropData
from task1_1 import BaselineResNet
from task1_2 import SEResNet

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10

def generate_and_save_cam(dataset, img_idx, cam, device, output_path_cam, output_path_orig=None, target_class=None):
    """Generates and saves the Grad-CAM visualization and the original image."""
    input_tensor, true_label = dataset[img_idx]
    print(f"-> Processing index {img_idx} (True Label: {true_label.item()})")
    
    input_tensor = input_tensor.unsqueeze(0).to(device)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    rgb_img_float = input_tensor.squeeze().cpu().numpy()
    rgb_img_float = np.moveaxis(rgb_img_float, 0, -1)
    rgb_img_float = (rgb_img_float * std) + mean
    rgb_img_float = np.clip(rgb_img_float, 0, 1)

    # Save the original denormalized image if a path is provided
    if output_path_orig and not os.path.exists(output_path_orig):
        # Convert float [0, 1] to uint8 [0, 255] and change RGB to BGR for OpenCV
        orig_img_uint8 = (rgb_img_float * 255).astype(np.uint8)
        orig_img_bgr = cv2.cvtColor(orig_img_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path_orig, orig_img_bgr)
        print(f"   Saved original to {output_path_orig}")

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    # Generate the Map
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Overlay and Save
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    cv2.imwrite(output_path_cam, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    print(f"   Saved CAM to {output_path_cam}")

def main():
    # Setting the seed ensures identical image selection across different script runs
    np.random.seed(42)
    
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for CNNs (Task 3.1)")
    parser.add_argument('--model_type', type=str, required=True, choices=['resnet', 'seresnet'])
    parser.add_argument('--weights_path', type=str, required=True, help="Path to .pth model weights")
    parser.add_argument('--img_dir', type=str, default="./A3_Dataset")
    parser.add_argument('--csv_path', type=str, default="./A3_Dataset/test.csv")
    parser.add_argument('--img_idx', type=int, default=None, help="Specific index. If omitted, takes 1 random image per class.")
    parser.add_argument('--output_path', type=str, default="visualizations/gradcam_result.png")
    parser.add_argument('--target_class', type=int, default=None)
    args = parser.parse_args()

    # Safely create the output directory if it doesn't already exist
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Load label map to get class names
    label_map_path = os.path.join(args.img_dir, "label_map.json")
    try:
        with open(label_map_path, 'r') as f:
            label_map = json.load(f)
        # Reverse the map to go from Index -> ClassName
        idx_to_class = {v: k for k, v in label_map.items()}
    except FileNotFoundError:
        print(f"Warning: {label_map_path} not found. Falling back to numerical indices.")
        idx_to_class = {i: f"class_{i}" for i in range(NUM_CLASSES)}

    print("Loading dataset...")
    dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.csv_path)

    print(f"Loading {args.model_type} model...")
    if args.model_type == 'resnet':
        model = BaselineResNet(NUM_CLASSES)
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
        # FIXED: Points to the final BasicBlock of the ResNet backbone
        target_layers = [model.backbone.layer4[-1]]
        
    elif args.model_type == 'seresnet':
        model = SEResNet(NUM_CLASSES)
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
        # model.block4[-1] targets the SEBlock itself
        target_layers = [model.block4[-1]]

    model = model.to(device)
    model.eval()

    cam = GradCAM(model=model, target_layers=target_layers)

    base_path, ext = os.path.splitext(args.output_path)

    if args.img_idx is not None:
        if args.img_idx >= len(dataset):
            raise IndexError(f"img_idx {args.img_idx} is out of bounds.")
        
        out_path_orig = f"{base_path}_original{ext}"
        generate_and_save_cam(dataset, args.img_idx, cam, device, args.output_path, out_path_orig, args.target_class)
    else:
        print("No img_idx provided. Generating Grad-CAM for 1 random image per class...")
        df = dataset.df
        
        for c in range(NUM_CLASSES):
            class_indices = df.index[df['Label'] == c].tolist()
            if not class_indices:
                continue
                
            random_idx = np.random.choice(class_indices)
            class_name = idx_to_class.get(c, f"class_{c}")
            
            # Using the actual class name for the file outputs
            out_path_cam = f"{base_path}_{args.model_type}_{class_name}{ext}"
            out_path_orig = f"{base_path}_original_{class_name}{ext}"
            
            generate_and_save_cam(dataset, random_idx, cam, device, out_path_cam, out_path_orig, args.target_class)

if __name__ == "__main__":
    main()