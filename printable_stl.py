#!/usr/bin/env python3
"""
printable_stl.py -- turn a frozen-inference-moment .npz into a WATERTIGHT,
connected, self-supporting solid you can actually slice and 3D-print.

The on-screen viz is line-art (zero-thickness curves + points floating in space) --
gorgeous on a monitor, impossible to print. Here we build the same idea as REAL
solid geometry, sized in millimetres:

  * base ring -- a solid torus at the bottom: the context tokens, and the anchor
  * spine     -- a solid column up the centre, radius = residual-stream norm
                 (the thought thickening with depth)
  * struts    -- solid tubes for the strongest attention links, each running from
                 the spine (at that layer's height) down to a token on the base
                 ring; thickness = weight. Every strut touches spine + ring, so the
                 whole thing is ONE connected body.
  * crown     -- the top logit candidates as beads on stems off the apex (the
                 chosen word largest); stems connect to the spine -> no floaters.

Everything is boolean-unioned into a single watertight manifold (manifold3d), with
a printable minimum strut thickness. Outputs next to the .npz:
  *_print.stl   the printable solid
  *_print.png   a shaded preview of the solid

Usage:  python printable_stl.py [path/to/moment_*.npz]
"""
import sys, os, glob, json
import numpy as np
import trimesh

# ---- print knobs (millimetres) ----
H_MM      = 130.0     # overall spine/height envelope
R_MM      = 46.0      # base-ring radius
RING_T    = 3.2       # base-ring tube radius
SPINE_MIN = 2.4       # spine radius floor
SPINE_MAX = 9.0       # spine radius at peak residual norm
STRUT_MIN = 1.4       # min strut radius -> 2.8 mm tubes (FDM-printable)
STRUT_MAX = 3.6       # strut radius at max attention weight
K_STRUTS  = 64        # strongest attention links -> struts
STEM_R    = 1.4       # crown stem radius
BEAD_MIN  = 2.2
BEAD_MAX  = 6.5
N_CROWN   = 16
N_SINK    = 1
Z_TOP     = H_MM * 0.80   # spine apex height (leaves room for the crown above)
ADD_BASE  = True          # flat plinth + engraved nameplate -> finished desk piece
PLINTH_H  = 9.0           # base thickness (mm); flat bottom prints without support


def find_npz(arg):
    if arg:
        return arg
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
    c = sorted(glob.glob(os.path.join(here, "moment_*.npz")), key=os.path.getmtime)
    if not c:
        sys.exit("no moment_*.npz found in ./captures")
    return c[-1]


def load(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(z["meta_json"].item() if hasattr(z["meta_json"], "item")
                      else str(z["meta_json"]))
    attn = z["attention"].astype(np.float32)
    hidden = z["hidden"].astype(np.float32)
    logits = z["logits"].astype(np.float32)
    attended = [str(x) for x in z["attended_tokens"]]
    return meta, attn, hidden, logits, attended


def cyl(p0, p1, r, sections=14):
    return trimesh.creation.cylinder(radius=r, segment=(np.asarray(p0, float),
                                                        np.asarray(p1, float)),
                                     sections=sections)


def build_parts(meta, attn, hidden, logits, attended):
    A = attn.mean(axis=1)                         # (L, kv)
    L, kv = A.shape
    sinks = np.argsort(A.mean(axis=0))[::-1][:N_SINK]
    Ar = A.copy(); Ar[:, sinks] = 0.0
    W = Ar / (float(Ar.max()) or 1.0)             # 0..1, sink removed
    norms = np.linalg.norm(hidden, axis=1); nn = norms / norms.max()

    th = 2 * np.pi * np.arange(kv) / kv
    cx, cy = R_MM * np.cos(th), R_MM * np.sin(th)
    zl = np.linspace(RING_T + 6, Z_TOP, L)        # per-layer heights on the spine

    parts = []

    # base ring (solid torus) -- the context, and the foot it stands on
    parts.append(trimesh.creation.torus(major_radius=R_MM, minor_radius=RING_T,
                                        major_sections=110, minor_sections=18))

    # spine: stacked cylinders between layer heights, radius tracks residual norm
    zc = np.linspace(0.0, Z_TOP, L + 1)
    nnf = np.interp(zc, np.linspace(0.0, Z_TOP, len(nn)), nn)
    for a in range(len(zc) - 1):
        r = SPINE_MIN + (SPINE_MAX - SPINE_MIN) * 0.5 * (nnf[a] + nnf[a + 1])
        parts.append(cyl((0, 0, zc[a]), (0, 0, zc[a + 1]), max(SPINE_MIN, r), sections=20))
    apex = np.array([0, 0, Z_TOP])

    # struts: strongest attention links, spine(height zl) -> token on the base ring
    flat = sorted(((float(W[l, i]), l, i) for l in range(L) for i in range(kv)),
                  reverse=True)[:K_STRUTS]
    for w, l, i in flat:
        r = STRUT_MIN + (STRUT_MAX - STRUT_MIN) * w
        parts.append(cyl((0, 0, zl[l]), (cx[i], cy[i], RING_T), r, sections=10))

    # crown: top candidates as beads on stems off the apex (chosen = biggest, central)
    p = np.exp(logits - logits.max()); p /= p.sum()
    idx = np.argsort(p)[::-1][:N_CROWN]; pr = p[idx]
    for rank, pp in enumerate(pr):
        ang = 2.399963 * rank                                  # golden angle spiral
        rad = 3.0 + (R_MM * 0.40) * np.sqrt(rank / max(1, N_CROWN))
        z = Z_TOP + 7.0 + 14.0 * np.sqrt(rank / max(1, N_CROWN))
        top = np.array([rad * np.cos(ang), rad * np.sin(ang), z])
        parts.append(cyl(apex, top, STEM_R, sections=10))
        br = BEAD_MIN + (BEAD_MAX - BEAD_MIN) * (pp / pr.max())
        bead = trimesh.creation.icosphere(subdivisions=2, radius=br)
        bead.apply_translation(top)
        parts.append(bead)

    return parts, dict(L=L, kv=kv, sink=[attended[s].strip() for s in sinks])


def unite(parts):
    """Return one watertight manifold. Try boolean union, fall back to voxel remesh."""
    for eng in ("manifold", None):
        try:
            m = (trimesh.boolean.union(parts, engine=eng) if eng
                 else trimesh.boolean.union(parts))
            if m is not None and len(m.faces) and m.is_volume:
                return m, f"boolean:{eng or 'auto'}"
            print(f"[stl] boolean {eng or 'auto'}: not a clean volume, "
                  f"watertight={getattr(m,'is_watertight',None)}")
        except Exception as e:
            print(f"[stl] boolean {eng or 'auto'} failed: {type(e).__name__}: {e}")

    print("[stl] falling back to voxel remesh (guaranteed watertight)")
    comb = trimesh.util.concatenate(parts)
    pitch = STRUT_MIN * 0.55
    vg = comb.voxelized(pitch=pitch).fill()
    m = vg.marching_cubes
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=8)
    m.merge_vertices(); m.fix_normals()
    return m, f"voxel remesh (pitch {pitch:.2f} mm)"


def preview_png(mesh, meta, info, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    m = mesh.copy()
    if len(m.faces) > 14000:
        try:
            m = m.simplify_quadric_decimation(14000)
        except Exception:
            pass
    tris = m.triangles
    n = m.face_normals
    light = np.array([0.4, -0.7, 0.6]); light = light / np.linalg.norm(light)
    inten = np.clip(n @ light, 0.12, 1.0)
    base = np.array([0.92, 0.62, 0.28])                     # warm amber
    fc = np.clip(base[None, :] * inten[:, None], 0, 1)

    fig = plt.figure(figsize=(10, 12), facecolor="black")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("black")
    pc = Poly3DCollection(tris, facecolors=fc, edgecolors="none")
    ax.add_collection3d(pc)
    b = m.bounds
    ax.set_xlim(b[0, 0], b[1, 0]); ax.set_ylim(b[0, 1], b[1, 1]); ax.set_zlim(b[0, 2], b[1, 2])
    ax.set_box_aspect((b[1, 0]-b[0, 0], b[1, 1]-b[0, 1], (b[1, 2]-b[0, 2])))
    ax.set_axis_off(); ax.view_init(elev=14, azim=-54)
    fig.suptitle(f"printable solid · {meta['model_id']} · word born {meta['newborn_token']!r}",
                 color="white", fontsize=12, y=0.90)
    fig.savefig(png, dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)


def _text_solid(s, size, depth):
    """Extrude a text string into a watertight 3D solid (letter holes via even-odd)."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    from shapely.geometry import Polygon, MultiPolygon
    from functools import reduce
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = []
    for loop in tp.to_polygons():
        if len(loop) < 3:
            continue
        p = Polygon(loop)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    geom = reduce(lambda a, b: a.symmetric_difference(b), polys)   # even-odd fill rule
    geoms = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    solids = []
    for g in geoms:
        if getattr(g, "area", 0.0) < 0.05:
            continue
        try:
            solids.append(trimesh.creation.extrude_polygon(g, height=depth))
        except Exception:
            pass
    return trimesh.util.concatenate(solids) if solids else None


def _place(m, cx, cy, top_z, engrave):
    b = m.bounds
    m.apply_translation((cx - 0.5*(b[0, 0]+b[1, 0]),
                         cy - 0.5*(b[0, 1]+b[1, 1]),
                         (top_z - engrave) - b[0, 2]))
    return m


def build_base(meta):
    """A flat plinth + a front nameplate with the word + model engraved into it."""
    PZ = 0.6                                    # plinth top (fuses ring + spine base)
    pr = R_MM + 8.0
    solids = []
    plinth = trimesh.creation.cylinder(radius=pr, height=PLINTH_H, sections=160)
    plinth.apply_translation((0, 0, PZ - PLINTH_H/2.0))
    solids.append(plinth)
    pw, pd = 68.0, 26.0                         # nameplate tab at the front (-Y)
    py = -(pr + pd/2.0 - 11.0)
    placard = trimesh.creation.box((pw, pd, PLINTH_H))
    placard.apply_translation((0, py, PZ - PLINTH_H/2.0))
    solids.append(placard)

    cuts = []
    top_z = PZ
    word = (meta.get("newborn_token") or "?").strip() or "?"
    line1 = f'"{word}"'
    line2 = f"Qwen3-8B  ·  H={float(meta.get('entropy', 0)):.2f}"
    try:
        m1 = _text_solid(line1, size=10.0, depth=3.0)
        if m1 is not None:
            cuts.append(_place(m1, 0.0, py + 5.0, top_z, engrave=1.4))
        m2 = _text_solid(line2, size=5.2, depth=3.0)
        if m2 is not None:
            cuts.append(_place(m2, 0.0, py - 6.0, top_z, engrave=1.4))
    except Exception as e:
        print(f"[stl] text engrave skipped ({type(e).__name__}: {e})")
    return solids, cuts


def main():
    path = find_npz(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"[stl] source: {path}")
    meta, attn, hidden, logits, attended = load(path)
    parts, info = build_parts(meta, attn, hidden, logits, attended)
    base_solids, text_cuts = build_base(meta) if ADD_BASE else ([], [])
    print(f"[stl] {len(parts) + len(base_solids)} solid primitives "
          f"({info['L']} layers x {info['kv']} tokens; sink {info['sink']}); uniting ...")
    mesh, how = unite(parts + base_solids)
    for tc in text_cuts:                        # engrave the nameplate
        try:
            d = trimesh.boolean.difference([mesh, tc], engine="manifold")
            if d is not None and len(d.faces) and d.is_volume:
                mesh = d
        except Exception as e:
            print(f"[stl] engrave diff failed: {type(e).__name__}: {e}")

    base = path[:-4]
    png = base + "_print.png"
    try:
        preview_png(mesh, meta, info, png)
        print(f"[stl] preview   : {png}")
    except Exception as e:
        print(f"[stl] preview failed ({type(e).__name__}: {e})")

    ext = mesh.extents
    print(f"[stl] method    : {how}")
    print(f"[stl] in-memory : watertight={mesh.is_watertight} volume={mesh.is_volume} "
          f"bodies={mesh.body_count} tris={len(mesh.faces):,} "
          f"vol={mesh.volume/1000:.1f}cm^3 size={ext[0]:.0f}x{ext[1]:.0f}x{ext[2]:.0f}mm")

    # STL is float32 per-facet (universal; slicers auto-merge the seams). 3MF/OBJ/PLY
    # keep the shared-vertex manifold and reload perfectly watertight.
    outs = []
    for fmt in ("stl", "3mf", "obj", "ply"):
        f = base + "_print." + fmt
        try:
            mesh.export(f); outs.append((fmt, f))
        except Exception as e:
            print(f"[stl] export {fmt:4} unsupported here ({type(e).__name__})")

    print("[stl] reload validation (faithful, process=False):")
    for fmt, f in outs:
        try:
            r = trimesh.load(f, process=False)
            if isinstance(r, trimesh.Scene):
                r = trimesh.util.concatenate(tuple(r.geometry.values()))
            note = "  <- recommended for printing" if fmt == "3mf" else (
                   "  (per-facet; slicers weld on import)" if fmt == "stl" else "")
            print(f"    {fmt:4} watertight={str(r.is_watertight):5} bodies={r.body_count}  "
                  f"{os.path.basename(f)}{note}")
        except Exception as e:
            print(f"    {fmt:4} reload failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
