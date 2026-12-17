import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

# ── mask definitions ──────────────────────────────────────────────────────────

MASK_DEFS = [
    {"label": "High cloud top",      "color": "#000000"},   # 0
    {"label": "Mid-level cloud top", "color": "#868686"},   # 1
    {"label": "Low cloud top",       "color": "#FFFFFF"},   # 2
    {"label": "Thin cloud (MTG)",    "color": "#ffb000"},   # 3  — never combines
    {"label": "Medium cloud",        "color": "#00CCCC"},   # 4
    {"label": "Thick cloud",         "color": "#dc267f"},   # 5
    #{"label": "3X only",             "color": "#33aa55"},   # 6
]

HEIGHT_MASKS    = [0, 1, 2]
THICKNESS_MASKS = [4, 5]
MTG_MASK        = 3            # standalone only — never combined

# ── build all valid combinations ─────────────────────────────────────────────

entries = []

# single masks (including MTG standalone)
for i, md in enumerate(MASK_DEFS):
    entries.append({
        "indices": [i],
        "color":   np.array(to_rgb(md["color"])),
        "label":   md["label"],
    })

# height + thickness combinations (MTG excluded from all combos)
for h_idx in HEIGHT_MASKS:
    for t_idx in THICKNESS_MASKS:
        color = (np.array(to_rgb(MASK_DEFS[h_idx]["color"])) +
                 np.array(to_rgb(MASK_DEFS[t_idx]["color"]))) / 2
        entries.append({
            "indices": [h_idx, t_idx],
            "color":   color,
            "label":   MASK_DEFS[h_idx]["label"] + "\n+ " + MASK_DEFS[t_idx]["label"],
        })

# ── plot ──────────────────────────────────────────────────────────────────────

n      = len(entries)
n_cols = 4
n_rows = int(np.ceil(n / n_cols))

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(n_cols * 3.5, n_rows * 2.5))
axes = axes.ravel()

for k, entry in enumerate(entries):
    ax    = axes[k]
    color = np.clip(entry["color"], 0, 1)
    ax.set_facecolor(color)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(entry["label"], fontsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("lightgray")
        spine.set_linewidth(1)

    idx_str    = "+".join(str(x) for x in entry["indices"])
    text_color = "white" if np.mean(color) < 0.5 else "black"
    ax.text(0.05, 0.05, f"[{idx_str}]", transform=ax.transAxes,
            fontsize=8, color=text_color, va="bottom")

for k in range(n, len(axes)):
    axes[k].set_visible(False)

fig.suptitle("All valid colour combinations\n(MTG-only never combines)", fontsize=13)
fig.tight_layout()
plt.show()