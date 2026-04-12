import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ─── Label Mapping ────────────────────────────────────────
LABEL2IDX = {"Refuted": 0, "Supported": 1, "Uncertain": 2}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

# ─── Transforms ───────────────────────────────────────────
def get_transforms(split="train", img_size=224):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

# ─── Dataset ──────────────────────────────────────────────
class CheXpertClaimDataset(Dataset):
    def __init__(self, df, transform=None):
        """
        Args:
            df: DataFrame with columns [image_path, claim, label]
            transform: torchvision transforms
        """
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load image
        try:
            img = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

        if self.transform:
            img = self.transform(img)

        claim = row["claim"]
        label = LABEL2IDX[row["label"]]

        return img, claim, label

# ─── Data Loader Factory ──────────────────────────────────
def get_dataloaders(csv_path, sample_size=None, val_size=0.15,
                    test_size=0.15, batch_size=32, img_size=224,
                    num_workers=4, seed=42):
    """
    Loads claims_all.csv, splits into train/val/test,
    returns three DataLoaders.
    """
    df = pd.read_csv(csv_path)

    # Optional balanced sampling
    if sample_size:
        n = sample_size // 3
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(min(len(x), n), random_state=seed)
        ).reset_index(drop=True)

    print(f"Total samples: {len(df)}")
    print(df["label"].value_counts())

    # Split: train / val / test
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(
        df, test_size=val_size + test_size,
        stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=test_size / (val_size + test_size),
        stratify=temp_df["label"], random_state=seed
    )

    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Datasets
    train_ds = CheXpertClaimDataset(train_df, transform=get_transforms("train", img_size))
    val_ds   = CheXpertClaimDataset(val_df,   transform=get_transforms("val",   img_size))
    test_ds  = CheXpertClaimDataset(test_df,  transform=get_transforms("test",  img_size))

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


# ─── Quick Test ───────────────────────────────────────────
if __name__ == "__main__":
    CSV = "/home/guts/project_root/data/chexpert/claims_all.csv"
    train_loader, val_loader, test_loader = get_dataloaders(
        CSV, sample_size=3000, batch_size=8
    )
    imgs, claims, labels = next(iter(train_loader))
    print(f"\nBatch test:")
    print(f"  Images shape : {imgs.shape}")
    print(f"  Claims       : {claims[:2]}")
    print(f"  Labels       : {labels[:2]}")
    print("\nDataset is working correctly!")
