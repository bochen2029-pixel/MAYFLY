#!/usr/bin/env python3
"""
Wrap the activation heightfield into radial / spherical forms.

Flat map -> polar: neuron axis becomes ANGLE, depth (layer) axis becomes RADIUS,
firing stays as height. Two poles of the same idea + a globe:

  mountain : deep layers at the CENTRE  -> an Everest whose summit is the deep-layer
             firing, broad base = the diffuse early layers  (radius = depth to centre)
  caldera  : deep layers at the RIM     -> the deep-layer ridge wrapped into a raised
             ring around a calm early-layer basin
  globe    : layer = latitude (deep -> north pole), neuron = longitude, firing = relief
             -> a 'neural planet' with a spiky polar crown

Usage:  python radial.py path/to/moment_*.npz [palette]
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

npz = sys.argv[1]
PAL = sys.argv[2] if len(sys.argv) > 2 else "turbo"
z = np.load(npz, allow_pickle=True)
meta = json.loads(z["meta_json"].item())
N = np.abs(z["neurons"].astype(np.float32))
L, D = N.shape

COLS = 256
D2 = (D // COLS) * COLS
A = N[:, :D2].reshape(L, COLS, D2 // COLS).mean(-1)
A = np.log1p(A)
lo, hi = np.percentile(A, 2), np.percentile(A, 99.5)
A = np.clip((A - lo) / (hi - lo + 1e-9), 0, 1)

def blur(a, k):
    p = np.pad(a, ((k, k), (k, k)), mode="edge"); o = np.zeros_like(a)
    for i in range(-k, k+1):
        for j in range(-k, k+1):
            o += p[k+i:k+i+a.shape[0], k+j:k+j+a.shape[1]]
    return o / ((2*k+1)**2)

ROWS = 150
xs = np.linspace(0, L-1, ROWS)
Ai = np.stack([np.interp(xs, np.arange(L), A[:, c]) for c in range(COLS)], axis=1)
Z = blur(Ai, 3)
Z = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9)
Zc = np.concatenate([Z, Z[:, :1]], axis=1)        # close the angular seam
theta = np.linspace(0, 2*np.pi, COLS + 1)
rr = np.linspace(0, 1, ROWS)                       # 0 = early layer, 1 = deep layer
CMAP = plt.get_cmap(PAL)
R_MIN = 0.04

def shade(H):
    ls = LightSource(azdeg=300, altdeg=45)
    rgb = ls.shade(H, cmap=CMAP, vert_exag=4, blend_mode="soft")
    rgb[..., :3] = np.clip(rgb[..., :3] * (0.5 + 0.5*H)[..., None], 0, 1)
    return rgb

def save(fig, tag):
    stem = npz.replace(".npz", f"_radial_{tag}")
    fig.savefig(stem + ".jpg", dpi=170, facecolor="black", bbox_inches="tight",
                pil_kwargs={"quality": 92})
    plt.close(fig); print(stem + ".jpg")

def disk(tag, deep_center, VE, elev, azim, label):
    frac = (1 - rr) if deep_center else rr         # radius fraction per row
    radius = R_MIN + frac * (1 - R_MIN)
    R = radius[:, None] * np.ones((1, COLS + 1))
    X = R * np.cos(theta)[None, :]; Y = R * np.sin(theta)[None, :]
    fig = plt.figure(figsize=(11, 11), facecolor="black")
    ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("black")
    ax.plot_surface(X, Y, Zc * VE, facecolors=shade(Zc), rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    ax.set_axis_off(); ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((2, 2, VE * 1.45))
    fig.suptitle(f"{label}  ·  '{meta['newborn_token'].strip()}'  ·  Qwen3-8B\n"
                 f"radius = depth · angle = neuron · height = firing",
                 color="white", y=0.93, fontsize=12)
    save(fig, tag)

def globe(tag, VE, elev, azim):
    lat = np.linspace(-np.pi/2*0.90, np.pi/2*0.90, ROWS)   # deep layers -> north pole
    Rs = 1.0 + VE * Zc
    X = Rs*np.cos(lat)[:, None]*np.cos(theta)[None, :]
    Y = Rs*np.cos(lat)[:, None]*np.sin(theta)[None, :]
    Zz = Rs*np.sin(lat)[:, None]*np.ones((1, COLS+1))
    fig = plt.figure(figsize=(11, 11), facecolor="black")
    ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("black")
    ax.plot_surface(X, Y, Zz, facecolors=shade(Zc), rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    ax.set_axis_off(); ax.view_init(elev=elev, azim=azim); ax.set_box_aspect((1, 1, 1))
    fig.suptitle(f"GLOBE  ·  '{meta['newborn_token'].strip()}'  ·  Qwen3-8B\n"
                 f"latitude = depth (deep -> north pole) · longitude = neuron · relief = firing",
                 color="white", y=0.95, fontsize=12)
    save(fig, tag)

disk("mountain", True, 1.25, 30, -55, "MOUNTAIN")
disk("caldera", False, 1.05, 28, -55, "CALDERA")
globe("globe", 0.5, 16, -55)
