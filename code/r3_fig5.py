"""Re-draw Fig 5 with the SAME computation as the original tune_parameters.py
(cv2.imread, width>320 downscale, H in [12,65], S>S_min, V>40, pass if ratio>=tau),
on the same folders (test_rice: 500 rice images; test_noise: 1,000 OOD images).
Only titles/caption-level labels are corrected and the selected operating point is marked."""
import os, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

RICE = r"D:\Rice_Disease_Project\test_rice"; NOISE = r"D:\Rice_Disease_Project\test_noise"
TAUS = [0.04, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]; SS = [40, 50, 60, 70, 80]
OUT = r"D:\科研工作\PLos One\小修\投稿文件\Figures_R3"

def ratios(folder):
    R = []
    for f in os.listdir(folder):
        if not f.lower().endswith((".jpg", ".png", ".jpeg")): continue
        img = cv2.imread(os.path.join(folder, f))
        if img is None: R.append([0.0] * len(SS)); continue
        h, w = img.shape[:2]
        if w > 320: img = cv2.resize(img, (0, 0), fx=320 / w, fy=320 / w)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        base = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 65) & (hsv[..., 2] > 40)
        R.append([np.count_nonzero(base & (hsv[..., 1] > s)) / (img.shape[0] * img.shape[1]) for s in SS])
    return np.array(R)

r, n = ratios(RICE), ratios(NOISE)
ret = np.array([[(r[:, i] >= t).mean() * 100 for t in TAUS] for i in range(len(SS))])
rej = np.array([[(n[:, i] < t).mean() * 100 for t in TAUS] for i in range(len(SS))])
print("n_rice", len(r), "n_noise", len(n)); print("S=60,tau=0.35 -> rej %.1f ret %.1f" % (rej[2, 9], ret[2, 9]))
np.savetxt(os.path.join(os.path.dirname(__file__), "results", "r3", "fig5_rejection.csv"), rej, fmt="%.1f", delimiter=",")
np.savetxt(os.path.join(os.path.dirname(__file__), "results", "r3", "fig5_retention.csv"), ret, fmt="%.1f", delimiter=",")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
for ax, M, cmap, vmin, vmax, title, lab in (
        (axes[0], rej, "YlOrRd", None, None, "(a) OOD rejection rate on the 1,000 OOD images", "OOD rejection rate (%)"),
        (axes[1], ret, "Greens", 95, 100, "(b) Rice retention rate on 500 rice images", "Rice retention rate (%)")):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(SS)):
        for j in range(len(TAUS)):
            v = M[i, j]; norm = (v - (vmin if vmin is not None else M.min())) / ((vmax if vmax else M.max()) - (vmin if vmin is not None else M.min()) + 1e-9)
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5, color="white" if norm > 0.6 else "black")
    ax.add_patch(plt.Rectangle((9 - 0.5, 2 - 0.5), 1, 1, fill=False, ec="blue", lw=1.4))
    ax.set_xticks(range(len(TAUS)), [f"{t:g}" for t in TAUS], fontsize=6.5, rotation=45); ax.set_yticks(range(len(SS)), SS, fontsize=6.5)
    ax.set_xlabel(r"Vegetation ratio threshold ($\tau_{env}$)"); ax.set_ylabel(r"Saturation threshold ($S_{min}$)")
    ax.set_title(title, fontsize=8); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(lab, fontsize=7); cb.ax.tick_params(labelsize=6.5)
plt.tight_layout()
png = os.path.join(OUT, "Fig5.png"); fig.savefig(png, dpi=300)
Image.open(png).convert("RGB").save(os.path.join(OUT, "Fig5.tif"), dpi=(300, 300), compression="tiff_lzw")
print("saved")
