import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

with open('/home/guts/project_root/outputs/advanced/history.json') as f:
    h = json.load(f)

# Separate stages
s1 = [x for x in h if x['stage'] == 1]
s2 = [x for x in h if x['stage'] == 2]

# Continuous epoch axis: stage1 = 1..5, stage2 = 6..end
e1 = list(range(1, len(s1) + 1))
e2 = list(range(len(s1) + 1, len(s1) + len(s2) + 1))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Training History — 2-Stage Fine-Tuning", fontsize=14, fontweight='bold', y=1.01)

SPLIT = len(s1) + 0.5

# ── F1 plot ───────────────────────────────────────────────
a1.plot(e1, [x['train_f1'] for x in s1], 'o-', color='#2166AC', linewidth=2, label='Train F1')
a1.plot(e1, [x['val_f1']   for x in s1], 's-', color='#D6604D', linewidth=2, label='Val F1')
a1.plot(e2, [x['train_f1'] for x in s2], 'o-', color='#2166AC', linewidth=2)
a1.plot(e2, [x['val_f1']   for x in s2], 's-', color='#D6604D', linewidth=2)

a1.axvline(x=SPLIT, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
a1.axvspan(1, SPLIT,       alpha=0.06, color='#2166AC', label='Stage 1 (frozen)')
a1.axvspan(SPLIT, e2[-1]+0.5, alpha=0.06, color='#D6604D', label='Stage 2 (full FT)')

a1.set_title("Macro-F1 over Epochs", fontsize=13)
a1.set_xlabel("Epoch", fontsize=12)
a1.set_ylabel("F1 Score", fontsize=12)
a1.tick_params(labelsize=11)
a1.legend(fontsize=10, loc='lower right')
a1.grid(True, alpha=0.35)

# Stage labels
a1.text((1 + SPLIT) / 2, a1.get_ylim()[0] + 0.002,
        'Stage 1\n(encoders frozen)', ha='center', fontsize=9,
        color='#2166AC', alpha=0.85)
a1.text((SPLIT + e2[-1]) / 2, a1.get_ylim()[0] + 0.002,
        'Stage 2\n(full fine-tune)', ha='center', fontsize=9,
        color='#D6604D', alpha=0.85)

# ── Loss plot ─────────────────────────────────────────────
a2.plot(e1, [x['train_loss'] for x in s1], 'o-', color='#2166AC', linewidth=2, label='Train Loss')
a2.plot(e1, [x['val_loss']   for x in s1], 's-', color='#D6604D', linewidth=2, label='Val Loss')
a2.plot(e2, [x['train_loss'] for x in s2], 'o-', color='#2166AC', linewidth=2)
a2.plot(e2, [x['val_loss']   for x in s2], 's-', color='#D6604D', linewidth=2)

a2.axvline(x=SPLIT, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
a2.axvspan(1, SPLIT,          alpha=0.06, color='#2166AC')
a2.axvspan(SPLIT, e2[-1]+0.5, alpha=0.06, color='#D6604D')

a2.set_title("Loss over Epochs", fontsize=13)
a2.set_xlabel("Epoch", fontsize=12)
a2.set_ylabel("Loss", fontsize=12)
a2.tick_params(labelsize=11)
a2.legend(fontsize=10, loc='upper right')
a2.grid(True, alpha=0.35)

a2.text((1 + SPLIT) / 2, a2.get_ylim()[1] - 0.005,
        'Stage 1\n(encoders frozen)', ha='center', fontsize=9,
        color='#2166AC', alpha=0.85, va='top')
a2.text((SPLIT + e2[-1]) / 2, a2.get_ylim()[1] - 0.005,
        'Stage 2\n(full fine-tune)', ha='center', fontsize=9,
        color='#D6604D', alpha=0.85, va='top')

plt.tight_layout()
plt.savefig('/home/guts/project_root/outputs/advanced/training_history.png',
            dpi=200, bbox_inches='tight', facecolor='white')
print('✅ Saved training_history.png')
