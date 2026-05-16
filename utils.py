import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=1.0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        focal_loss = self.alpha * (1 - pt + 1e-6) ** self.gamma * ce_loss
        
        return focal_loss.mean()

def train(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_targets.extend(y.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    roc_auc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='macro')

    return total_loss / len(val_loader), acc, f1, roc_auc


def plot_training_curves(history, save_path="training_curves.png"):
    num_plots = len(history)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 5))
    
    if num_plots == 1:
        axes = [axes]
        
    for ax, (title, curves) in zip(axes, history.items()):
        for label, data in curves.items():
            epochs = range(1, len(data) + 1)
            ax.plot(epochs, data, marker='o', label=label)
            
        ax.set_title(title)
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Score / Value")
        ax.legend()
        ax.grid(True)
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")