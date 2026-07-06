#!/usr/bin/env python3
"""
landscape.py -- the captured neuron firing as a glowing 'loss-landscape' /
SETI-waterfall relief. Depth (layers) runs back->front; the neuron axis runs
left->right; height = |SwiGLU activation|. A glowing ridgeline traces the hottest
neuron-region as it migrates through depth.

Usage:  python landscape.py path/to/moment_*.npz [palette]   (palette e.g. turbo, inferno, magma)
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

CLEAN = "--clean" in sys.argv          # museum art: render without the title bar
_args = [a for a in sys.argv[1:] if a != "--clean"]
npz = _args[0]
PALETTE = _args[1] if len(_args) > 1 else "turbo"
z = np.load(npz, allow_pickle=True)
meta = json.loads(z["meta_json"].item())
N = np.abs(z["neurons"].astype(np.float32))            # (L, D) SwiGLU firing
L, D = N.shape

COLS = 256
D2 = (D // COLS) * COLS
A = N[:, :D2].reshape(L, COLS, D2 // COLS).mean(-1)     # (L, COLS)
A = np.log1p(A)
lo, hi = np.percentile(A, 2), np.percentile(A, 99.5)
A = np.clip((A - lo) / (hi - lo + 1e-9), 0, 1)

def blur(a, k):
    p = np.pad(a, ((k, k), (k, k)), mode="edge"); o = np.zeros_like(a)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            o += p[k+i:k+i+a.shape[0], k+j:k+j+a.shape[1]]
    return o / ((2*k+1)**2)

ROWS = 170
xs = np.linspace(0, L - 1, ROWS)
Ai = np.stack([np.interp(xs, np.arange(L), A[:, c]) for c in range(COLS)], axis=1)
Z = blur(Ai, 3)
Z = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9)
# make the relief a touch more pronounced: stretch contrast around the median
# (basin sinks, ridge rises) so the low<->high difference stands out more
CONTRAST = 1.30
_mid = float(np.median(Z))
Z = np.clip((Z - _mid) * CONTRAST + _mid, 0.0, 1.0)
Z = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9)

VE = 56.0
Zp = Z * VE
X, Y = np.meshgrid(np.arange(COLS), np.arange(ROWS))

cmap = plt.get_cmap(PALETTE)
ls = LightSource(azdeg=305, altdeg=40)
rgb = ls.shade(Z, cmap=cmap, vert_exag=5, blend_mode="soft")
rgb[..., :3] = np.clip(rgb[..., :3] * (0.45 + 0.55 * Z)[..., None], 0, 1)   # emissive peaks

# subtle 'descent' path: the centre-of-mass of firing at each depth, smoothed
cols_idx = np.arange(COLS)
cen = np.array([(Z[r] * cols_idx).sum() / (Z[r].sum() + 1e-9) for r in range(ROWS)])
rk = 9
cen = np.convolve(np.pad(cen, (rk, rk), mode="edge"), np.ones(2*rk+1)/(2*rk+1), "valid")
cz = np.array([Z[r, int(round(np.clip(cen[r], 0, COLS-1)))] for r in range(ROWS)]) * VE + 1.2

def render(elev, azim, tag):
    fig = plt.figure(figsize=(16, 10), facecolor="black")
    ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("black")
    ax.plot_surface(X, Y, Zp, facecolors=rgb, rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    ax.plot(cen, np.arange(ROWS), cz, color="white", lw=1.1, alpha=0.4)
    ax.set_axis_off(); ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((COLS, ROWS, VE * 1.4))
    if not CLEAN:
        fig.suptitle(f"activation landscape  ·  Qwen3-8B  ·  '{meta['newborn_token'].strip()}'"
                     f"  ·  entropy {meta['entropy']:.2f}  ·  {L} layers deep",
                     color="white", y=0.9, fontsize=13)
    stem = npz.replace(".npz", f"_landscape_{tag}" + ("_clean" if CLEAN else ""))
    fig.savefig(stem + ".png", dpi=190, facecolor="black", bbox_inches="tight")
    fig.savefig(stem + ".jpg", dpi=190, facecolor="black", bbox_inches="tight",
                pil_kwargs={"quality": 92})
    plt.close(fig)
    print(stem + ".jpg")

render(33, -60, "hero")
render(60, -90, "top")
