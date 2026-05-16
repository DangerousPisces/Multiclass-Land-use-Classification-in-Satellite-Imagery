import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json 
import argparse
import os

from load_data import CropData
from utils import evaluate  
from task1_2 import SEResNet 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser(description="Test SEResNet18")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset')
    parser.add_argument('--model_path', type=str, required=True, help='Path to .pth file')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    with open(os.path.join(args.data_dir, 'label_map.json'), 'r') as f:
        label_map = json.load(f)
    
    num_classes = len(label_map)
    test_dataset = CropData(img_dir_path=args.data_dir, csv_file_path=os.path.join(args.data_dir, 'test.csv'))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=4)

    model = SEResNet(num_classes).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    print(f"Testing model: {args.model_path}")
    _, test_acc, test_f1, test_auc = evaluate(model, test_loader, criterion, device)

    print("-" * 30)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")
    print(f"Test Macro AUC: {test_auc:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    main()