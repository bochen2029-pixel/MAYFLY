#!/usr/bin/env python3
"""
THE BECOMING FIELD.

The LOVE activation landscape, frozen, with a vector field showing where it is
headed for the immediately-next token. Two real states (token t = 'love', token
t+1 = 'each') on a shared scale; the arrows are their difference:

  * base surface   = the 'love' terrain (turbo relief)
  * ghost mesh     = the 'each' terrain, faint (its shape, superimposed)
  * arrows         = at ~100 grid points, rise where the next token fires HARDER
                     (gold, up) and fall where it fades (cool, down); a small
                     lateral lean toward the next surface's gradient gives the
                     CFD flow feel (that lean is decorative -- neuron order is
                     arbitrary; the vertical rise/fall is the real signal).

Usage:  python becoming.py love.npz next.npz
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Line3DCollection

love_npz, next_npz = sys.argv[1], sys.argv[2]
COLS, ROWS, VE, LEAN = 200, 150, 56.0, 16.0

def load(npz):
    z = np.load(npz, allow_pickle=True)
    return np.abs(z["neurons"].astype(np.float32)), json.loads(z["meta_json"].item())

Nl, Ml = load(love_npz)
Nn, Mn = load(next_npz)
L, D = Nl.shape
D2 = (D // COLS) * COLS
binn = lambda N: np.log1p(N[:, :D2].reshape(L, COLS, D2 // COLS).mean(-1))
Al, An = binn(Nl), binn(Nn)

# SHARED normalization so the difference is meaningful
both = np.concatenate([Al, An])
lo, hi = np.percentile(both, 2), np.percentile(both, 99.5)
Al = np.clip((Al - lo) / (hi - lo + 1e-9), 0, 1)
An = np.clip((An - lo) / (hi - lo + 1e-9), 0, 1)

def blur(a, k):
    p = np.pad(a, ((k, k), (k, k)), mode="edge"); o = np.zeros_like(a)
    for i in range(-k, k+1):
        for j in range(-k, k+1):
            o += p[k+i:k+i+a.shape[0], k+j:k+j+a.shape[1]]
    return o / ((2*k+1)**2)

xs = np.linspace(0, L-1, ROWS)
up = lambda A: blur(np.stack([np.interp(xs, np.arange(L), A[:, c]) for c in range(COLS)], axis=1), 3)
Zl, Zn = up(Al), up(An)
mid = float(np.median(Zl))                       # shared contrast pivot
ctr = lambda Z: np.clip((Z - mid) * 1.30 + mid, 0, 1)
Zl, Zn = ctr(Zl), ctr(Zn)

X, Y = np.meshgrid(np.arange(COLS), np.arange(ROWS))
ls = LightSource(azdeg=305, altdeg=40)
rgb = ls.shade(Zl, cmap=plt.get_cmap("turbo"), vert_exag=4, blend_mode="soft")
rgb[..., :3] = np.clip(rgb[..., :3] * (0.30 + 0.45*Zl)[..., None], 0, 1)   # dim so arrows pop
rgb[..., 3] = 0.62                                                          # translucent -> field shows through

fig = plt.figure(figsize=(16, 11), facecolor="black")
ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("black")
ax.plot_surface(X, Y, Zl*VE, facecolors=rgb, rstride=1, cstride=1,
                linewidth=0, antialiased=True, shade=False)
ax.plot_wireframe(X, Y, Zn*VE, rstride=12, cstride=14, color="#8fe0ff",
                  linewidth=0.35, alpha=0.14)

# ~100 thin arrows on a grid, each colored the COMPLEMENT of the terrain beneath
# it so it stands out (yellow over blue, cyan over red, ...). Direction (up = rising
# toward the next token) carries the sign; colour is free for contrast. The delta is
# small vs the terrain, so it's sqrt-scaled to a visible length.
turbo = plt.get_cmap("turbo")
gr = np.linspace(6, ROWS-6, 10).astype(int)
gc = np.linspace(6, COLS-6, 10).astype(int)
pts = [(int(r), int(c)) for r in gr for c in gc]
DZ = np.array([Zn[r, c] - Zl[r, c] for r, c in pts])
smag = np.sign(DZ) * np.sqrt(np.abs(DZ))
Wsc = 30.0 / (np.abs(smag).max() + 1e-9)
UP = np.array([0.0, 0.0, 1.0])
segs, cols = [], []
for (r, c), sm in zip(pts, smag):
    x, y, z0 = float(c), float(r), Zl[r, c]*VE + 1.0
    gx = (Zn[r, min(c+3, COLS-1)] - Zn[r, max(c-3, 0)]) * 6.0
    gy = (Zn[min(r+3, ROWS-1), c] - Zn[max(r-3, 0), c]) * 6.0
    T = np.array([x, y, z0]); H = np.array([x+gx, y+gy, z0 + sm*Wsc])
    d = H - T; Ln = float(np.linalg.norm(d)) + 1e-9; u = d / Ln
    perp = np.cross(u, UP)
    perp = np.array([1.0, 0, 0]) if np.linalg.norm(perp) < 1e-6 else perp/np.linalg.norm(perp)
    back = H - 0.30*Ln*u
    comp = np.clip((1.0 - np.array(turbo(float(Zl[r, c]))[:3])) * 1.05, 0, 1)
    color = (comp[0], comp[1], comp[2], 0.95)
    for seg in ([T, H], [H, back + 0.14*Ln*perp], [H, back - 0.14*Ln*perp]):
        segs.append(seg); cols.append(color)
ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=0.9))

ax.set_axis_off(); ax.view_init(elev=26, azim=-58)
ax.set_box_aspect((COLS, ROWS, VE*1.5))
fig.suptitle(f"THE BECOMING FIELD   ·   '{Ml['newborn_token'].strip()}'  →  '{Mn['newborn_token'].strip()}'   ·   Qwen3-8B\n"
             f"thin arrows (complement of the terrain beneath) rise where the next token fires harder · exaggerated   ·   ghost = the next word's shape",
             color="white", y=0.93, fontsize=13)
stem = love_npz.replace(".npz", "_becoming")
fig.savefig(stem + ".jpg", dpi=160, facecolor="black", bbox_inches="tight", pil_kwargs={"quality": 92})
fig.savefig(stem + ".png", dpi=160, facecolor="black", bbox_inches="tight")
print(stem + ".jpg")
