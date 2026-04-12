"""
Baseline model for Clinical Claim Verification.
Pipeline: Frozen ResNet50 image features + TF-IDF text features
          -> Logistic Regression classifier
"""
import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ─── Config ───────────────────────────────────────────────
DATA_PATH   = "/home/guts/project_root/data/chexpert/claims_all.csv"
OUTPUT_DIR  = "/home/guts/project_root/outputs/baseline"
SAMPLE_SIZE = 20000
BATCH_SIZE  = 64
IMG_SIZE    = 224
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")

# ─── 1. Load Data ─────────────────────────────────────────
print("\n[1/6] Loading data...")
df = pd.read_csv(DATA_PATH)
df = df.groupby("label", group_keys=False).apply(
    lambda x: x.sample(min(len(x), SAMPLE_SIZE // 3), random_state=42)
).reset_index(drop=True)
print(f"Samples: {len(df)}")
print(df["label"].value_counts())

# ─── 2. Encode Labels ─────────────────────────────────────
le = LabelEncoder()
df["label_enc"] = le.fit_transform(df["label"])
print(f"\nLabel mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ─── 3. Extract Image Features (frozen ResNet50) ──────────
print("\n[2/6] Extracting image features...")
weights = models.ResNet50_Weights.DEFAULT
model   = models.resnet50(weights=weights)
model.fc = torch.nn.Identity()
model   = model.to(DEVICE).eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def extract_features(paths, model, transform, batch_size=BATCH_SIZE):
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Batches"):
        imgs = []
        for p in paths[i:i+batch_size]:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(transform(img))
            except Exception:
                imgs.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))
        batch = torch.stack(imgs).to(DEVICE)
        with torch.no_grad():
            feats.append(model(batch).cpu().numpy())
    return np.vstack(feats)

img_features = extract_features(df["image_path"].tolist(), model, transform)
print(f"Image features: {img_features.shape}")

# ─── 4. Extract Text Features (TF-IDF) ───────────────────
print("\n[3/6] Extracting text features...")
tfidf         = TfidfVectorizer(max_features=500)
text_features = tfidf.fit_transform(df["claim"]).toarray()
print(f"Text features: {text_features.shape}")

# ─── 5. Combine + Split ───────────────────────────────────
print("\n[4/6] Combining features...")
X = np.hstack([img_features, text_features])
y = df["label_enc"].values
print(f"Combined shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ─── 6. Train ─────────────────────────────────────────────
print("\n[5/6] Training Logistic Regression...")
clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                         random_state=42)
clf.fit(X_train, y_train)

# ─── 7. Evaluate ──────────────────────────────────────────
print("\n[6/6] Evaluating...")
y_pred = clf.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
f1     = f1_score(y_test, y_pred, average="macro")
cm     = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred,
                                target_names=le.classes_)

print(f"\n{'='*40}")
print(f"Accuracy : {acc:.4f}")
print(f"Macro-F1 : {f1:.4f}")
print(f"{'='*40}")
print(f"\nClassification Report:\n{report}")

# ─── 8. Save Confusion Matrix ─────────────────────────────
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Baseline Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()
print(f"\nConfusion matrix saved → {cm_path}")

# ─── 9. Save Model ────────────────────────────────────────
joblib.dump(clf,   os.path.join(OUTPUT_DIR, "lr_model.pkl"))
joblib.dump(tfidf, os.path.join(OUTPUT_DIR, "tfidf.pkl"))
joblib.dump(le,    os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
print(f"Models saved → {OUTPUT_DIR}/")