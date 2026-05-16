import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader
import json 
import argparse
import os

from load_data import CropData
from utils import FocalLoss, train, evaluate, plot_training_curves

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)

        self.excite = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.squeeze(x)                 # (B, C, 1, 1)
        y = torch.flatten(y, 1)             # (B, C)
        y = self.excite(y)                  # (B, C)
        y = y.unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1)
        return x * y
    
class SEResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        self.block1 = nn.Sequential(resnet.layer1, SEBlock(64))
        self.block2 = nn.Sequential(resnet.layer2, SEBlock(128))
        self.block3 = nn.Sequential(resnet.layer3, SEBlock(256))
        self.block4 = nn.Sequential(resnet.layer4, SEBlock(512))

        self.head = nn.Sequential(
            resnet.avgpool,
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.head(x)
        return x

def main():
    parser = argparse.ArgumentParser(description="Train SEResNet18 for Land-use Classification")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--output_dir', type=str, default=".", help='Directory to save weights and plots')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train')
    parser.add_argument('--loss', type=str, default='ce', choices=['ce', 'focal'], help='Loss function: "ce" or "focal"')
    parser.add_argument('--gamma', type=float, default=2.0, help='Gamma value for Focal Loss')
    parser.add_argument('--alpha', type=float, default=1.0, help='Alpha value for Focal Loss')
    parser.add_argument('--use_scheduler', action='store_true', help='Use Warmup + Cosine Scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=3, help='Duration of the linear warmup')
    args = parser.parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    with open(os.path.join(args.data_dir, 'label_map.json'), 'r') as f:
        label_map = json.load(f)
    
    num_classes = len(label_map)

    train_dataset = CropData(img_dir_path=args.data_dir, csv_file_path=os.path.join(args.data_dir, 'train.csv'))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    val_dataset = CropData(img_dir_path=args.data_dir, csv_file_path=os.path.join(args.data_dir, 'validation.csv'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=4)

    model = SEResNet(num_classes).to(device)

    sched_suffix = f"_w{args.warmup_epochs}_cos" if args.use_scheduler else ""
    lr_str = str(args.lr).replace(".", "p")

    if args.loss == 'focal':
        criterion = FocalLoss(gamma=args.gamma, alpha=args.alpha)
        save_path = os.path.join(args.output_dir, f"resnet18_se_focal_g{args.gamma}_lr{lr_str}{sched_suffix}.pth")
        curve_save_path = os.path.join(args.output_dir, f"resnet18_se_focal_curves_g{args.gamma}_lr{lr_str}{sched_suffix}.png")
        print(f"Using Focal Loss (Gamma: {args.gamma}, Target LR: {args.lr})...")
    else:
        criterion = nn.CrossEntropyLoss()
        save_path = os.path.join(args.output_dir, f"resnet18_se_baseline_lr{lr_str}{sched_suffix}.pth")
        curve_save_path = os.path.join(args.output_dir, f"resnet18_se_baseline_curves_lr{lr_str}{sched_suffix}.png")
        print(f"Using Cross Entropy Loss (Target LR: {args.lr})...")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    if args.use_scheduler:
        warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup_epochs)
        cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(args.epochs - args.warmup_epochs))
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[args.warmup_epochs])

    best_auc = 0.0

    history = {
        'Loss': {'Train': [], 'Validation': []},
        'Performance Metrics': {'Accuracy': [], 'F1-Score': [], 'AUC': []}
    }

    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]['lr']
        
        train_loss = train(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_f1, val_auc = evaluate(model, val_loader, criterion, device)

        history['Loss']['Train'].append(train_loss)
        history['Loss']['Validation'].append(val_loss)
        history['Performance Metrics']['Accuracy'].append(val_acc)
        history['Performance Metrics']['F1-Score'].append(val_f1)
        history['Performance Metrics']['AUC'].append(val_auc)

        print(f"Epoch [{epoch+1}/{args.epochs}] | LR: {current_lr:.6f}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}! (Best AUC improved)")
            
        if args.use_scheduler:
            scheduler.step()
        print("-" * 30)

    plot_training_curves(history, save_path=curve_save_path)

if __name__ == "__main__":
    main()