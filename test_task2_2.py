import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json 
import timm
import argparse
import os

from load_data import CropData
from utils import evaluate  
from task2_2 import replace_layernorm_with_dyt # Imported from training script

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser(description="Test DeiT-3 with DyT")
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    with open(os.path.join(args.data_dir, 'label_map.json'), 'r') as f:
        label_map = json.load(f)

    num_classes = len(label_map)
    test_dataset = CropData(img_dir_path=args.data_dir, csv_file_path=os.path.join(args.data_dir, 'test.csv'))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=4)

    model = timm.create_model('deit3_small_patch16_224.fb_in1k', pretrained=False, num_classes=num_classes)
    replace_layernorm_with_dyt(model)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    
    print(f"Evaluating {args.model_path} on the test set...")
    _, test_acc, test_f1, test_auc = evaluate(model, test_loader, criterion, device)

    print("-" * 30)
    print("FINAL TEST METRICS:")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Macro F1:  {test_f1:.4f}")
    print(f"Macro AUC: {test_auc:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    main()