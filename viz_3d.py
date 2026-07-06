#!/usr/bin/env python3
"""
viz_3d.py -- turn a frozen-inference-moment .npz into an aesthetic 3D object.

The "attention cathedral":
  * the kv_len context tokens stand around a ring (the base),
  * the model's layers stack upward on Z,
  * each layer's attention fans out as glowing spokes from a central spine to the
    tokens it looked at (color+brightness+thickness = attention weight),
  * the residual-stream norm swells the spine (the thought thickening with depth),
  * the full pre-sampling logit cloud floats above as a crown, chosen word in gold.

The dominant attention *sink* (the BOS/first token, which every head parks weight
on) is removed so the semantically meaningful attention structure is what you see.

Outputs next to the .npz:
  *_3d.png    high-res dark still (quick look / share)
  *_3d.html   self-contained interactive scene (orbit + zoom in a browser)
  *_3d.stl    printable mesh (spine + strongest spokes + crown nodes)

Usage:  python viz_3d.py [path/to/moment_*.npz]   (no arg = newest in ./captures)
"""
import sys, os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# ----------------------------------------------------------------------------- knobs
RING_R    = 1.0     # radius of the context-token ring
HEIGHT    = 2.3     # total stack height
CROWN_DZ  = 0.55    # how far above the top the logit crown floats
N_SINK    = 1       # attention-sink columns to drop (BOS token parks huge weight)
GAMMA     = 0.55    # <1 lifts faint spokes so deeper structure shows
MIN_W     = 0.05    # skip spokes below this normalized weight -- declutter
STL_SPOKES = 340    # strongest spokes to solidify for the printable mesh
STL_MM    = 90.0    # longest STL dimension, mm

MAGMA = colormaps["magma"]; VIRIDIS = colormaps["viridis"]; PLASMA = colormaps["plasma"]


# ----------------------------------------------------------------------------- load
def find_npz(arg):
    if arg:
        return arg
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
    cands = sorted(glob.glob(os.path.join(here, "moment_*.npz")), key=os.path.getmtime)
    if not cands:
        sys.exit("no moment_*.npz found in ./captures")
    return cands[-1]


def load(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(z["meta_json"].item() if hasattr(z["meta_json"], "item")
                      else str(z["meta_json"]))
    attn = z["attention"].astype(np.float32)          # (L, heads, kv)
    hidden = z["hidden"].astype(np.float32)           # (L+1, H)
    logits = z["logits"].astype(np.float32)
    attended = [str(x) for x in z["attended_tokens"]]
    return meta, attn, hidden, logits, attended


def geometry(attn, hidden):
    """Weights with the attention sink removed + ring/spine coordinates."""
    A = attn.mean(axis=1)                             # (L, kv) mean over heads
    L, kv = A.shape
    sinks = list(np.argsort(A.mean(axis=0))[::-1][:N_SINK])
    Ar = A.copy()
    for s in sinks:
        Ar[:, s] = 0.0
    gmax = float(Ar.max()) or 1.0
    W = (Ar / gmax) ** GAMMA                          # (L, kv) in [0,1], sink-free
    th = 2 * np.pi * np.arange(kv) / kv
    cx, cy = RING_R * np.cos(th), RING_R * np.sin(th)
    zl = np.linspace(0.0, HEIGHT, L)
    norms = np.linalg.norm(hidden, axis=1)
    return W, sinks, L, kv, cx, cy, zl, norms


def crown_points(logits, topn=40):
    p = np.exp(logits - logits.max()); p /= p.sum()
    idx = np.argsort(p)[::-1][:topn]
    return idx, p[idx]


# ----------------------------------------------------------------------------- matplotlib still
def render_png(base, meta, W, sinks, L, kv, cx, cy, zl, norms, logits, attended):
    segs, cols, lws = [], [], []
    # vertical glowing strands: each context token is a string that lights up at
    # the depths (layers) where this token actually attended to it.
    for i in range(kv):
        for l in range(L - 1):
            w = 0.5 * (W[l, i] + W[l + 1, i])
            r, g, b, _ = MAGMA(0.10 + 0.90 * w)
            a = float(np.clip(0.04 + 1.15 * w, 0, 1))
            segs.append([(cx[i], cy[i], zl[l]), (cx[i], cy[i], zl[l + 1])])
            cols.append((r, g, b, a))
            lws.append(0.5 + 3.5 * w)

    fig = plt.figure(figsize=(12, 12), facecolor="black")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("black")
    ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=lws))

    # bright nodes where attention actually concentrates (fireflies on the strands)
    nn = [(cx[i], cy[i], zl[l], W[l, i]) for l in range(L) for i in range(kv) if W[l, i] > 0.45]
    if nn:
        nx, ny, nz, nw = zip(*nn)
        ax.scatter(nx, ny, nz, s=[8 + 70*w for w in nw], c=nw, cmap="magma",
                   vmin=0, vmax=1, alpha=0.95, depthshade=False)

    # depth spine: swells with residual-stream norm
    znorm = np.linspace(0, HEIGHT, len(norms))
    ns = norms / norms.max()
    ax.plot([0]*len(znorm), [0]*len(znorm), znorm, color="white", lw=1.0, alpha=0.4)
    ax.scatter([0]*len(norms), [0]*len(norms), znorm, s=6 + 120 * ns,
               c=znorm, cmap="viridis", alpha=0.95, depthshade=False)

    # context ring + labels for the most-attended (sink-free) tokens
    ax.plot(np.append(cx, cx[0]), np.append(cy, cy[0]), [0]*(kv+1),
            color="white", lw=0.5, alpha=0.15)
    colsum = W.sum(axis=0)
    hot = np.argsort(colsum)[::-1][:16]
    ax.scatter(cx[hot], cy[hot], [0]*len(hot), s=8 + 60*(colsum[hot]/colsum.max()),
               c="#7fbfff", alpha=0.9, depthshade=False)
    for i in hot:
        ax.text(cx[i]*1.1, cy[i]*1.1, 0.0, attended[i].strip()[:12],
                color="#9fd3ff", fontsize=7, ha="center", va="center")

    # logit crown: the uncollapsed cloud, chosen word in gold
    idx, pr = crown_points(logits, 40)
    zc = HEIGHT + CROWN_DZ
    ang = np.linspace(0, 6 * np.pi, len(idx))
    rad = np.linspace(0.05, RING_R * 0.85, len(idx))
    xc, yc = rad * np.cos(ang), rad * np.sin(ang)
    zz = zc + np.linspace(0, 0.55, len(idx))
    ax.scatter(xc, yc, zz, s=30 + 950 * (pr / pr.max()), c=pr, cmap="plasma",
               alpha=0.9, depthshade=False)
    ax.scatter([xc[0]], [yc[0]], [zz[0]], s=300, c="gold", edgecolors="white",
               depthshade=False, zorder=10)
    ax.text(xc[0], yc[0], zz[0] + 0.16, meta["newborn_token"].strip(),
            color="gold", fontsize=14, ha="center", weight="bold")
    for k in range(min(12, len(idx))):
        ax.plot([xc[k], 0], [yc[k], 0], [zz[k], HEIGHT], color="#ffd27f",
                lw=0.4, alpha=0.22)

    ax.set_box_aspect((1, 1, 1.4))
    ax.set_axis_off()
    ax.view_init(elev=12, azim=-52)
    sink_str = ", ".join(attended[s].strip()[:8] or "·" for s in sinks)
    ttl = (f"a frozen instant of inference   ·   {meta['model_id']}\n"
           f"the word born: {meta['newborn_token']!r}   ·   entropy {meta['entropy']:.2f} nats"
           f"   ·   {meta['kv_len']} context tokens · {L} layers"
           f"\n(attention sink '{sink_str}' removed to reveal the structure)")
    fig.suptitle(ttl, color="white", fontsize=12, y=0.92)
    fig.tight_layout()
    png = base + "_3d.png"
    fig.savefig(png, dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] still     : {png}")
    return png


# ----------------------------------------------------------------------------- plotly interactive
def render_html(base, meta, W, sinks, L, kv, cx, cy, zl, norms, logits, attended):
    try:
        import plotly.graph_objects as go
    except Exception as e:
        print(f"[viz] plotly unavailable ({e}); skipping HTML")
        return None

    fig = go.Figure()
    tiers = [(0.6, 1.01, 7, "#fcfdbf"), (0.35, 0.6, 4.5, "#fe9f6d"),
             (0.18, 0.35, 2.6, "#de4968"), (MIN_W, 0.18, 1.3, "#8c2981")]
    for lo, hi, width, color in tiers:
        xs, ys, zs = [], [], []
        for l in range(L):
            z = zl[l]
            for i in range(kv):
                if lo <= W[l, i] < hi:
                    xs += [0, cx[i], None]; ys += [0, cy[i], None]; zs += [z, z, None]
        if xs:
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                          line=dict(color=color, width=width), opacity=0.6,
                          hoverinfo="skip", name=f"attn {lo:.2f}-{hi:.2f}"))

    zc = np.linspace(0, HEIGHT, len(norms))
    fig.add_trace(go.Scatter3d(x=[0]*len(norms), y=[0]*len(norms), z=zc, mode="markers",
                  marker=dict(size=3 + 18*(norms/norms.max()), color=zc, colorscale="Viridis"),
                  name="residual spine",
                  text=[f"layer {i} · ||h||={n:.0f}" for i, n in enumerate(norms)],
                  hoverinfo="text"))

    colsum = W.sum(axis=0)
    fig.add_trace(go.Scatter3d(x=cx, y=cy, z=[0]*kv, mode="markers+text",
                  marker=dict(size=2 + 8*(colsum/ (colsum.max() or 1)), color="#9fd3ff"),
                  text=[t.strip()[:10] for t in attended], textfont=dict(size=8, color="#9fd3ff"),
                  textposition="bottom center",
                  hovertext=[f"{i}: {t!r}" for i, t in enumerate(attended)],
                  hoverinfo="text", name="context tokens"))

    idx, pr = crown_points(logits, 40)
    zt = HEIGHT + CROWN_DZ
    ang = np.linspace(0, 6*np.pi, len(idx)); rad = np.linspace(0.05, RING_R*0.85, len(idx))
    xc2, yc2 = rad*np.cos(ang), rad*np.sin(ang); zz = zt + np.linspace(0, 0.55, len(idx))
    fig.add_trace(go.Scatter3d(x=xc2, y=yc2, z=zz, mode="markers",
                  marker=dict(size=6 + 36*(pr/pr.max()), color=pr, colorscale="Plasma", opacity=0.9),
                  hovertext=[f"p={p:.3f}" for p in pr], hoverinfo="text", name="logit cloud"))
    fig.add_trace(go.Scatter3d(x=[xc2[0]], y=[yc2[0]], z=[zz[0]], mode="markers+text",
                  marker=dict(size=16, color="gold", line=dict(color="white", width=1)),
                  text=[meta["newborn_token"].strip()], textfont=dict(size=16, color="gold"),
                  textposition="top center", name="the word born"))

    ttl = (f"a frozen instant of inference · {meta['model_id']} · "
           f"word born {meta['newborn_token']!r} · entropy {meta['entropy']:.2f} nats")
    fig.update_layout(template="plotly_dark", title=ttl, showlegend=True,
                      scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                                 zaxis=dict(visible=False), aspectmode="manual",
                                 aspectratio=dict(x=1, y=1, z=1.4), bgcolor="black"),
                      paper_bgcolor="black")
    html = base + "_3d.html"
    fig.write_html(html, include_plotlyjs=True, full_html=True)
    print(f"[viz] interactive: {html}")
    return html


# ----------------------------------------------------------------------------- STL export
def export_stl(base, W, L, kv, cx, cy, zl, norms, logits):
    try:
        import trimesh
    except Exception as e:
        print(f"[viz] trimesh unavailable ({e}); skipping STL")
        return None

    parts = []
    zc = np.linspace(0, HEIGHT, len(norms)); ns = norms / norms.max()
    for z, n in zip(zc, ns):
        s = trimesh.creation.icosphere(subdivisions=1, radius=0.02 + 0.06 * n)
        s.apply_translation((0, 0, z)); parts.append(s)

    flat = [(W[l, i], l, i) for l in range(L) for i in range(kv)]
    flat.sort(reverse=True)
    for w, l, i in flat[:STL_SPOKES]:
        if w < MIN_W:
            break
        p0 = np.array([0, 0, zl[l]]); p1 = np.array([cx[i], cy[i], zl[l]])
        try:
            parts.append(trimesh.creation.cylinder(radius=0.006 + 0.03 * w,
                                                   segment=(p0, p1), sections=8))
        except Exception:
            pass

    idx, pr = crown_points(logits, 24)
    zt = HEIGHT + CROWN_DZ
    ang = np.linspace(0, 6*np.pi, len(idx)); rad = np.linspace(0.05, RING_R*0.85, len(idx))
    for a, rr, p in zip(ang, rad, pr):
        s = trimesh.creation.icosphere(subdivisions=1, radius=0.02 + 0.09*(p/pr.max()))
        s.apply_translation((rr*np.cos(a), rr*np.sin(a), zt)); parts.append(s)

    mesh = trimesh.util.concatenate(parts)
    mesh.apply_scale(STL_MM / float(mesh.extents.max()))
    stl = base + "_3d.stl"
    mesh.export(stl)
    print(f"[viz] printable : {stl}  ({len(mesh.vertices):,} verts, "
          f"{mesh.extents[0]:.0f}x{mesh.extents[1]:.0f}x{mesh.extents[2]:.0f} mm)")
    return stl


def main():
    path = find_npz(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"[viz] source: {path}")
    meta, attn, hidden, logits, attended = load(path)
    W, sinks, L, kv, cx, cy, zl, norms = geometry(attn, hidden)
    print(f"[viz] {L} layers x {kv} tokens; sink token(s) dropped: "
          f"{[attended[s].strip() for s in sinks]}; word born {meta['newborn_token']!r}")
    base = path[:-4]
    render_png(base, meta, W, sinks, L, kv, cx, cy, zl, norms, logits, attended)
    render_html(base, meta, W, sinks, L, kv, cx, cy, zl, norms, logits, attended)
    export_stl(base, W, L, kv, cx, cy, zl, norms, logits)
    print("[viz] done.")


if __name__ == "__main__":
    main()
