import pandas as pd
import os
import random

CSV_PATH    = "/home/guts/project_root/data/chexpert/chexpert_train.csv"
OUTPUT_PATH = "/home/guts/project_root/data/chexpert/claims_all.csv"
IMG_ROOT    = "/home/guts/project_root/data/chexpert"

# ─── Richer claim templates per finding ───────────────────
FINDING_TEMPLATES = {
    "No Finding": [
        "No acute cardiopulmonary finding is present.",
        "The chest radiograph is within normal limits.",
        "There is no evidence of acute disease.",
    ],
    "Enlarged Cardiomediastinum": [
        "The cardiomediastinal silhouette is enlarged.",
        "There is widening of the mediastinum.",
        "Enlarged cardiomediastinum is present on this view.",
    ],
    "Cardiomegaly": [
        "The cardiac silhouette is enlarged, consistent with cardiomegaly.",
        "Cardiomegaly is present.",
        "There is an increase in the cardiothoracic ratio suggesting cardiomegaly.",
    ],
    "Lung Opacity": [
        "There is an opacity within the lung.",
        "Lung opacity is present on this radiograph.",
        "An area of increased opacity is seen in the lung field.",
    ],
    "Lung Lesion": [
        "A pulmonary lesion is identified.",
        "There is a lung lesion present.",
        "A focal lung lesion is seen on this view.",
    ],
    "Edema": [
        "Pulmonary edema is present.",
        "There is evidence of interstitial edema.",
        "Findings are consistent with pulmonary edema.",
    ],
    "Consolidation": [
        "Consolidation is present in the lung.",
        "There is airspace consolidation.",
        "Lobar consolidation is identified on this radiograph.",
    ],
    "Pneumonia": [
        "The findings are consistent with pneumonia.",
        "Pneumonia is present.",
        "There is an infiltrate consistent with pneumonic process.",
    ],
    "Atelectasis": [
        "Atelectasis is present.",
        "There are atelectatic changes in the lung base.",
        "Linear atelectasis is identified.",
    ],
    "Pneumothorax": [
        "A pneumothorax is present.",
        "There is evidence of pneumothorax.",
        "Air is present in the pleural space consistent with pneumothorax.",
    ],
    "Pleural Effusion": [
        "A pleural effusion is present.",
        "There is blunting of the costophrenic angle suggesting pleural effusion.",
        "Pleural fluid is identified on this radiograph.",
    ],
    "Pleural Other": [
        "There is pleural thickening present.",
        "Pleural abnormality other than effusion is noted.",
        "Pleural disease is present.",
    ],
    "Fracture": [
        "A fracture is identified.",
        "There is evidence of a rib fracture.",
        "Osseous fracture is present on this view.",
    ],
    "Support Devices": [
        "Support devices are present and in appropriate position.",
        "Medical support devices are identified.",
        "There are support devices overlying the chest.",
    ],
}

def map_label(val):
    if val == 1.0:   return "Supported"
    elif val == 0.0: return "Refuted"
    elif val == -1.0: return "Uncertain"
    return None

print("Loading CSV...")
df = pd.read_csv(CSV_PATH)
triples = []

print("Generating enriched triples...")
for _, row in df.iterrows():
    rel_path = row["Path"].replace("\\", "/").replace("CheXpert-v1.0-small/train/", "")
    img_path = os.path.join(IMG_ROOT, "CheXpert-v1.0-small", rel_path)

    for finding, templates in FINDING_TEMPLATES.items():
        label = map_label(row.get(finding))
        if label is None:
            continue
        # Randomly pick one of the 3 templates for variety
        claim = random.choice(templates)
        triples.append({"image_path": img_path, "claim": claim, "label": label})

out_df = pd.DataFrame(triples)
out_df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Done! Total triples: {len(out_df)}")
print("\nLabel distribution:")
print(out_df["label"].value_counts())
print(f"\nUnique claims: {out_df['claim'].nunique()}")