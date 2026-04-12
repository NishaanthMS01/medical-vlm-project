import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
import json

# ─── Weighted Loss (helps uncertain class) ────────────────
def get_criterion(train_loader, device):
    """Compute inverse-frequency class weights from training data."""
    all_labels = []
    for _, _, labels in train_loader:
        all_labels.extend(labels.numpy())
    counts  = np.bincount(all_labels, minlength=3).astype(float)
    weights = 1.0 / np.sqrt(counts / counts.sum())  # sqrt = softer weighting
    weights = weights / weights.sum() * 3
    print(f"Class weights: {weights.round(3)}")
    return nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float).to(device),
        label_smoothing=0.1
    )

# ─── Train One Epoch ──────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss, all_preds, all_labels = 0, [], []

    for imgs, claims, labels in tqdm(loader, desc="  Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs, claims)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return (total_loss / len(loader),
            accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average="macro"))

# ─── Evaluate ─────────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []

    with torch.no_grad():
        for imgs, claims, labels in tqdm(loader, desc="  Val  ", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs, claims)
            total_loss += criterion(logits, labels).item()
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return (total_loss / len(loader),
            accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average="macro"))

# ─── Run One Stage ────────────────────────────────────────
def run_stage(stage, model, train_loader, val_loader,
              criterion, config, history):
    device     = config["device"]
    output_dir = config["output_dir"]
    epochs     = config[f"stage{stage}_epochs"]
    lr         = config[f"stage{stage}_lr"]

    print(f"\n{'='*55}")
    print(f"  Stage {stage} — {epochs} epochs | lr={lr}")
    if stage == 1:
        print("  Encoders FROZEN — training fusion + classifier only")
    else:
        print("  Encoders UNFROZEN — full fine-tuning")
    print(f"{'='*55}")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=config["weight_decay"]
    )
    scheduler = OneCycleLR(
        optimizer, max_lr=lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs, pct_start=0.1,       # 10% warmup
        anneal_strategy="cos"
    )

    best_val_f1 = 0
    patience    = 3
    no_improve  = 0

    for epoch in range(1, epochs + 1):
        print(f"\n  Epoch {epoch}/{epochs}")
        tr_loss, tr_acc, tr_f1 = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        vl_loss, vl_acc, vl_f1 = evaluate(
            model, val_loader, criterion, device
        )

        print(f"    Train → Loss:{tr_loss:.4f} Acc:{tr_acc:.4f} F1:{tr_f1:.4f}")
        print(f"    Val   → Loss:{vl_loss:.4f} Acc:{vl_acc:.4f} F1:{vl_f1:.4f}")

        history.append({
            "stage": stage, "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc, "train_f1": tr_f1,
            "val_loss":   vl_loss, "val_acc":   vl_acc, "val_f1":   vl_f1,
        })

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            no_improve  = 0
            torch.save(model.state_dict(),
                       os.path.join(output_dir, "best_model.pt"))
            print(f"Best model saved (Val F1: {best_val_f1:.4f})")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    return history

# ─── Full 2-Stage Training ────────────────────────────────
def train(model, train_loader, val_loader, config):
    os.makedirs(config["output_dir"], exist_ok=True)
    device   = config["device"]
    history  = []

    criterion = get_criterion(train_loader, device)

    # ── Stage 1: encoders frozen ──────────────────────────
    history = run_stage(1, model, train_loader, val_loader,
                        criterion, config, history)

    # ── Stage 2: unfreeze encoders ────────────────────────
    model.unfreeze_encoders()
    history = run_stage(2, model, train_loader, val_loader,
                        criterion, config, history)

    # Save history
    with open(os.path.join(config["output_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    best_f1 = max(h["val_f1"] for h in history)
    print(f"\nTraining complete! Best Val F1: {best_f1:.4f}")
    return history