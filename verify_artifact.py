#!/usr/bin/env python3
"""
Load a produced moment_*.npz back and check EVERY invariant in Section 9 of the
spec. Do not trust a clean capture exit -- this is the honest audit.

Usage:  python verify_artifact.py [path/to/moment_*.npz]
        (no arg = newest .npz in ./captures)
"""
import sys, os, glob, json
import numpy as np

TOL_SUM = 2e-2  # float16 attention rows over ~100 cols; spec says ~1e-2, allow a touch more


def find_npz(arg):
    if arg:
        return arg
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
    cands = sorted(glob.glob(os.path.join(here, "moment_*.npz")), key=os.path.getmtime)
    if not cands:
        sys.exit("no moment_*.npz found in ./captures")
    return cands[-1]


def main():
    path = find_npz(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"[verify] {path}\n")
    z = np.load(path, allow_pickle=True)
    meta = json.loads(z["meta_json"].item() if hasattr(z["meta_json"], "item") else str(z["meta_json"]))

    hidden = z["hidden"]; attention = z["attention"]; logits = z["logits"]
    attended = z["attended_tokens"]
    neurons = z["neurons"] if "neurons" in z.files else None

    L   = meta["num_layers"]; H = meta["hidden_size"]; heads = meta["num_heads"]
    inter = meta["intermediate_size"]; vocab = meta["vocab_size"]
    kv = meta["kv_len"]; plen = meta["prompt_len"]; gidx = meta["generated_index"]

    checks = []
    def rec(name, ok, detail):
        checks.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print(f"model={meta['model_id']}  load={meta.get('load_mode')}  decode={meta.get('decode_path')}")
    print(f"word born = {meta['newborn_token']!r} (id {meta['newborn_token_id']})  "
          f"g={gidx}  entropy={meta['entropy']:.4f}\n")

    # 1. shapes match config
    s_ok = (hidden.shape == (L + 1, H) and attention.shape == (L, heads, kv)
            and logits.shape == (vocab,))
    detail = f"hidden{hidden.shape}==(L+1,H)({L+1},{H}); attention{attention.shape}==(L,heads,kv)({L},{heads},{kv}); logits{logits.shape}==(vocab,)({vocab},)"
    if neurons is not None:
        s_ok = s_ok and neurons.shape == (L, inter)
        detail += f"; neurons{neurons.shape}==(L,inter)({L},{inter})"
    else:
        detail += "; neurons=ABSENT"
    rec("1 shapes vs config", s_ok, detail)
    rec("1b dtypes", hidden.dtype == np.float16 and logits.dtype == np.float32,
        f"hidden={hidden.dtype}(want f16) logits={logits.dtype}(want f32)")

    # 2. attention is a real softmax (rows sum to ~1)
    a32 = attention.astype(np.float32)
    sums = a32.sum(axis=-1)                       # (L, heads)
    dev = np.abs(sums - 1.0)
    worst = float(dev.max()); mean = float(dev.mean())
    # spot a few explicit pairs too
    pairs = [(0, 0), (L // 2, heads // 2), (L - 1, heads - 1)]
    spot = ", ".join(f"[{l},{h}]={sums[l,h]:.3f}" for l, h in pairs)
    rec("2 attention rows sum ~1", worst < TOL_SUM,
        f"max|sum-1|={worst:.4f} mean={mean:.5f} (tol {TOL_SUM}); spot {spot}")

    # 3. honest decode indexing
    rec("3 kv_len == prompt_len + generated_index", kv == plen + gidx,
        f"kv_len={kv} == prompt_len({plen}) + g({gidx}) = {plen + gidx}")

    # 4. meaningful indecision + logits sanity
    lg = logits.astype(np.float32)
    p = np.exp(lg - lg.max()); p /= p.sum()
    ent = float(-(p * np.log(p + 1e-12)).sum())
    rec("4 entropy > 0 (recomputed from logits)", ent > 0.0,
        f"entropy={ent:.4f} nats; meta says {meta['entropy']:.4f} "
        f"(match={abs(ent - meta['entropy']) < 0.05})")

    # 5. token mapping intact
    tok_ok = len(attended) == kv
    head = [str(x) for x in attended[:6]]; tail = [str(x) for x in attended[-6:]]
    rec("5 len(attended_tokens)==kv_len", tok_ok,
        f"len={len(attended)} == kv={kv}; head={head} ... tail={tail}")

    # 6. preview sanity: several competing candidates + rising residual norm
    order = np.argsort(p)[::-1]
    top5 = [(int(i), float(p[i])) for i in order[:5]]
    competing = int((p > 0.01).sum())
    rec("6a collapse has a real cloud (>=2 candidates with p>0.01)", competing >= 2,
        f"{competing} candidates with p>0.01; top-5 probs={[round(x[1],3) for x in top5]}")
    norms = np.linalg.norm(hidden.astype(np.float32), axis=1)
    rec("6b residual-norm curve varies across depth", float(norms.std()) > 1e-3,
        f"||h|| range [{norms.min():.2f}, {norms.max():.2f}] over {len(norms)} layers")
    png = path.replace(".npz", "_contact.png")
    exists = os.path.exists(png)
    size = os.path.getsize(png) if exists else 0
    rec("6c contact sheet PNG present", exists and size > 5000,
        f"{'exists' if exists else 'MISSING'} ({size} bytes): {png}")

    print()
    allok = all(checks)
    print(f"[verify] {'ALL CHECKS PASSED' if allok else 'SOME CHECKS FAILED'} "
          f"({sum(checks)}/{len(checks)})")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
