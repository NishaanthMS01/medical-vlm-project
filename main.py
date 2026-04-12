import os
import sys
import torch

sys.path.insert(0, "/home/guts/project_root/src")

from dataset  import get_dataloaders
from model    import MedicalVLM
from train    import train
from evaluate import (get_predictions, compute_metrics,
                      plot_confusion_matrix, plot_history, save_metrics)

# ─── Config ───────────────────────────────────────────────
CONFIG = {
    # Data
    "csv_path"       : "/home/guts/project_root/data/chexpert/claims_all.csv",
    "sample_size"    : None,         # full dataset — real class imbalance for weighted loss
    "val_size"       : 0.15,
    "test_size"      : 0.15,

    # Model
    "feat_dim"       : 512,
    "num_classes"    : 3,
    "freeze_image"   : True,         # start frozen for stage 1
    "freeze_text"    : True,

    # Stage 1 — train fusion + classifier only (fast)
    "stage1_epochs"  : 5,
    "stage1_lr"      : 1e-3,

    # Stage 2 — fine-tune full model (careful)
    "stage2_epochs"  : 10,
    "stage2_lr"      : 2e-5,

    # Shared
    "weight_decay"   : 1e-4,
    "batch_size"     : 32,
    "num_workers"    : 4,

    # Output
    "output_dir"     : "/home/guts/project_root/outputs/advanced",
    "device"         : "cuda" if torch.cuda.is_available() else "cpu",
}

# ─── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   Medical VLM — Clinical Claim Verification")
    print("=" * 55)
    print(f"  Device       : {CONFIG['device']}")
    print(f"  Sample size  : {CONFIG['sample_size']} (full dataset)")
    print(f"  Stage 1      : {CONFIG['stage1_epochs']} epochs @ lr={CONFIG['stage1_lr']}")
    print(f"  Stage 2      : {CONFIG['stage2_epochs']} epochs @ lr={CONFIG['stage2_lr']}")

    # ── 1. Data ───────────────────────────────────────────
    print("\n[1/4] Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(
        csv_path    = CONFIG["csv_path"],
        sample_size = CONFIG["sample_size"],
        val_size    = CONFIG["val_size"],
        test_size   = CONFIG["test_size"],
        batch_size  = CONFIG["batch_size"],
        num_workers = CONFIG["num_workers"],
    )

    # ── 2. Model ──────────────────────────────────────────
    print("\n[2/4] Building model...")
    model = MedicalVLM(
        feat_dim     = CONFIG["feat_dim"],
        num_classes  = CONFIG["num_classes"],
        freeze_image = CONFIG["freeze_image"],
        freeze_text  = CONFIG["freeze_text"],
    ).to(CONFIG["device"])
    total = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters : {total:,}")

    # ── 3. Train ──────────────────────────────────────────
    print("\n[3/4] Training (2-stage)...")
    history = train(model, train_loader, val_loader, CONFIG)

    # ── 4. Evaluate ───────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")
    best_path = os.path.join(CONFIG["output_dir"], "best_model.pt")
    model.load_state_dict(torch.load(best_path, map_location=CONFIG["device"]))
    print(f"  Loaded best model from {best_path}")

    labels, preds, probs = get_predictions(model, test_loader, CONFIG["device"])
    metrics = compute_metrics(labels, preds, probs)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    plot_confusion_matrix(labels, preds, CONFIG["output_dir"])
    plot_history(history, CONFIG["output_dir"])
    save_metrics(metrics, CONFIG["output_dir"])

    print("\n" + "=" * 55)
    print("   ✅ All done! Results saved to outputs/advanced/")
    print("=" * 55)