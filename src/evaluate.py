import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, roc_auc_score
)
from dataset import IDX2LABEL

# ─── Run Inference on Test Set ────────────────────────────
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, claims, labels in tqdm(loader, desc="Testing"):
            imgs   = imgs.to(device)
            logits = model(imgs, claims)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# ─── Compute All Metrics ──────────────────────────────────
def compute_metrics(labels, preds, probs):
    class_names = [IDX2LABEL[i] for i in range(3)]

    acc    = accuracy_score(labels, preds)
    f1     = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, target_names=class_names)

    # AUROC (one-vs-rest)
    try:
        auroc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        auroc = None

    # Expected Calibration Error (ECE)
    ece = compute_ece(labels, probs)

    metrics = {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "auroc":    round(auroc, 4) if auroc else None,
        "ece":      round(ece, 4)
    }

    print(f"\n{'='*45}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Macro-F1  : {f1:.4f}")
    print(f"  AUROC     : {auroc:.4f}" if auroc else "  AUROC     : N/A")
    print(f"  ECE       : {ece:.4f}")
    print(f"{'='*45}")
    print(f"\nClassification Report:\n{report}")

    return metrics

# ─── Expected Calibration Error ───────────────────────────
def compute_ece(labels, probs, n_bins=10):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies  = (predictions == labels).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i+1])
        if mask.sum() == 0:
            continue
        bin_acc  = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return ece

# ─── Plot Confusion Matrix ────────────────────────────────
def plot_confusion_matrix(labels, preds, output_dir):
    class_names = [IDX2LABEL[i] for i in range(3)]
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix — Advanced Model")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path)
    plt.close()
    print(f"Confusion matrix saved → {path}")

# ─── Plot Training History ────────────────────────────────
def plot_history(history, output_dir):
    epochs     = [h["epoch"]     for h in history]
    train_f1   = [h["train_f1"]  for h in history]
    val_f1     = [h["val_f1"]    for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"]   for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_f1,   label="Train F1",   marker="o")
    ax1.plot(epochs, val_f1,     label="Val F1",     marker="o")
    ax1.set_title("Macro-F1 over Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("F1 Score")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_loss, label="Train Loss", marker="o")
    ax2.plot(epochs, val_loss,   label="Val Loss",   marker="o")
    ax2.set_title("Loss over Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_history.png")
    plt.savefig(path)
    plt.close()
    print(f"Training history saved → {path}")

# ─── Save Metrics ─────────────────────────────────────────
def save_metrics(metrics, output_dir):
    path = os.path.join(output_dir, "metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {path}")
