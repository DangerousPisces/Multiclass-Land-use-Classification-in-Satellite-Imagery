import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json 
import timm
import argparse
import os

from load_data import CropData
from utils import FocalLoss, train, evaluate, plot_training_curves 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape):
        super(DynamicTanh, self).__init__()

        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.alpha = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        return torch.tanh(self.alpha * x)
    
def replace_layernorm_with_dyt(model):
    for name, module in model.named_children():
        if isinstance(module, nn.LayerNorm):
            setattr(model, name, DynamicTanh(module.normalized_shape))
        else:
            replace_layernorm_with_dyt(module)

def main():
    parser = argparse.ArgumentParser(description="Train DeiT-3 with DyT for Land-use Classification")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--output_dir', type=str, default=".", help='Directory to save weights and plots')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4, help='Target Learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='Total epochs')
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

    model = timm.create_model('deit3_small_patch16_224.fb_in1k', pretrained=True, num_classes=num_classes)
    replace_layernorm_with_dyt(model)
    model = model.to(device)

    sched_suffix = f"_w{args.warmup_epochs}_cos" if args.use_scheduler else ""
    lr_str = str(args.lr).replace(".", "p")

    if args.loss == 'focal':
        criterion = FocalLoss(gamma=args.gamma, alpha=args.alpha)
        save_path = os.path.join(args.output_dir, f"deit3_dyt_focal_g{args.gamma}_lr{lr_str}{sched_suffix}.pth")
        curve_save_path = os.path.join(args.output_dir, f"deit3_dyt_focal_curves_g{args.gamma}_lr{lr_str}{sched_suffix}.png")
    else:
        criterion = nn.CrossEntropyLoss()
        save_path = os.path.join(args.output_dir, f"deit3_dyt_baseline_lr{lr_str}{sched_suffix}.pth")
        curve_save_path = os.path.join(args.output_dir, f"deit3_dyt_baseline_curves_lr{lr_str}{sched_suffix}.png")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Implementing Chained Scheduler: Warmup -> Cosine Decay
    if args.use_scheduler:
        # Phase 1: Grow from 10% to 100% of target LR
        warmup_sched = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=args.warmup_epochs
        )
        # Phase 2: Decay from 100% to ~0% following a cosine curve
        cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=(args.epochs - args.warmup_epochs)
        )
        # SequentialLR handles the transition automatically at warmup_epochs
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, 
            schedulers=[warmup_sched, cosine_sched], 
            milestones=[args.warmup_epochs]
        )

    best_auc = 0.0
    history = {
        'Loss': {'Train': [], 'Validation': []},
        'Performance Metrics': {'Accuracy': [], 'F1-Score': [], 'AUC': []}
    }

    print(f"Starting Training | Scheduler: {args.use_scheduler} | Target LR: {args.lr}")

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
            print(f"Saved best model: {save_path}")
        
        # Update LR for the next epoch
        if args.use_scheduler:
            scheduler.step()
        print("-" * 30)

    plot_training_curves(history, save_path=curve_save_path)

if __name__ == "__main__":
    main()