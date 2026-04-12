import torch
import torch.nn as nn
from torchvision import models
from transformers import AutoTokenizer, AutoModel

# ─── Image Encoder (ResNet50) ─────────────────────────────
class ImageEncoder(nn.Module):
    def __init__(self, out_dim=512, freeze=True):
        super().__init__()
        weights      = models.ResNet50_Weights.DEFAULT
        base         = models.resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.proj    = nn.Linear(2048, out_dim)
        self.norm    = nn.LayerNorm(out_dim)

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def unfreeze(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def forward(self, x):
        f = self.encoder(x).flatten(1)
        return self.norm(self.proj(f))

# ─── Text Encoder (BioBERT) ───────────────────────────────
class TextEncoder(nn.Module):
    def __init__(self, model_name="dmis-lab/biobert-base-cased-v1.2",
                 out_dim=512, freeze=True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert      = AutoModel.from_pretrained(model_name)
        self.proj      = nn.Linear(768, out_dim)
        self.norm      = nn.LayerNorm(out_dim)

        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False

    def unfreeze(self):
        for p in self.bert.parameters():
            p.requires_grad = True

    def forward(self, claims, device):
        tokens = self.tokenizer(
            list(claims), padding=True, truncation=True,
            max_length=64, return_tensors="pt"
        ).to(device)
        out = self.bert(**tokens)
        cls = out.last_hidden_state[:, 0, :]
        return self.norm(self.proj(cls))

# ─── Cross-Attention Fusion ───────────────────────────────
class CrossAttentionFusion(nn.Module):
    """
    Lets image features attend to text features and vice versa,
    then combines both attended representations.
    """
    def __init__(self, feat_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.img2txt = nn.MultiheadAttention(feat_dim, num_heads,
                                             dropout=dropout, batch_first=True)
        self.txt2img = nn.MultiheadAttention(feat_dim, num_heads,
                                             dropout=dropout, batch_first=True)
        self.norm1   = nn.LayerNorm(feat_dim)
        self.norm2   = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, img_feat, txt_feat):
        # (B, feat_dim) -> (B, 1, feat_dim) for attention
        img = img_feat.unsqueeze(1)
        txt = txt_feat.unsqueeze(1)

        # Image attends to text
        img_att, _ = self.img2txt(query=img, key=txt, value=txt)
        img_out    = self.norm1(img_feat + self.dropout(img_att.squeeze(1)))

        # Text attends to image
        txt_att, _ = self.txt2img(query=txt, key=img, value=img)
        txt_out    = self.norm2(txt_feat + self.dropout(txt_att.squeeze(1)))

        return img_out, txt_out

# ─── Classifier Head ──────────────────────────────────────
class ClassifierHead(nn.Module):
    def __init__(self, feat_dim=512, num_classes=3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim // 2, num_classes)
        )

    def forward(self, img_feat, txt_feat):
        return self.net(torch.cat([img_feat, txt_feat], dim=1))

# ─── Full VLM ─────────────────────────────────────────────
class MedicalVLM(nn.Module):
    def __init__(self, feat_dim=512, num_classes=3,
                 freeze_image=True, freeze_text=True):
        super().__init__()
        self.image_encoder = ImageEncoder(out_dim=feat_dim, freeze=freeze_image)
        self.text_encoder  = TextEncoder(out_dim=feat_dim,  freeze=freeze_text)
        self.fusion        = CrossAttentionFusion(feat_dim=feat_dim, num_heads=8)
        self.classifier    = ClassifierHead(feat_dim=feat_dim, num_classes=num_classes)

    def unfreeze_encoders(self):
        """Call this in stage 2 to fine-tune the full model."""
        self.image_encoder.unfreeze()
        self.text_encoder.unfreeze()
        print("Encoders unfrozen for stage 2 fine-tuning")

    def forward(self, images, claims):
        device   = images.device
        img_feat = self.image_encoder(images)
        txt_feat = self.text_encoder(claims, device)
        img_att, txt_att = self.fusion(img_feat, txt_feat)
        return self.classifier(img_att, txt_att)


# ─── Quick Test ───────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model  = MedicalVLM(feat_dim=512, num_classes=3,
                        freeze_image=True, freeze_text=True).to(device)
    imgs   = torch.randn(4, 3, 224, 224).to(device)
    claims = ["Pleural effusion is present."] * 4

    logits = model(imgs, claims)
    print(f"Output shape     : {logits.shape}")

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total:,}")
    print(f"Trainable params : {trainable:,}  (stage 1 — encoders frozen)")

    model.unfreeze_encoders()
    trainable2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params : {trainable2:,}  (stage 2 — all unfrozen)")
    print("\nModel is working correctly!")