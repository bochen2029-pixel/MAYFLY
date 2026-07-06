#!/usr/bin/env python3
# =============================================================================
#  capture_inference_moment.py
#
#  A photographer's shutter for a language model.
#
#  It runs ONE honest autoregressive decode (real KV-cache path, exactly the
#  computation that happens during normal generation), watches for the single
#  token where the model was most undecided -- the apex of the leap -- and then
#  freezes that one token's ENTIRE interior to disk at full resolution:
#
#     * the residual stream at every layer      (the "depth" of the thought)
#     * every attention head's focus map        (what it was looking at)
#     * the MLP neuron activations per layer     (the interior firing)
#     * the full logit vector over the vocab     (the uncollapsed cloud)
#     * token-mapped metadata                    (so every index is a word)
#
#  The result is a single .npz artifact: one frozen instant of a mind computing
#  one word, high-resolution enough to blow up, transpose to 3D, and print.
#
#  Rig here: RTX 4070 Ti SUPER (16 GB), Windows 11, dense Qwen3-8B in 4-bit.
#  (The spec's "Qwen3.5-9B" is locally only a hybrid-attention VLM whose 24/32
#   linear-attention layers emit NO softmax matrix -> incompatible with this
#   artifact. Qwen3-8B is the nearest dense instruct: full attention every
#   layer, SwiGLU mlp.down_proj, same interior aesthetic. Recorded in meta.)
# =============================================================================

import os, sys, json, time, datetime

# Token strings can contain non-Latin characters the default Windows cp1252
# console cannot encode; make stdout/stderr UTF-8 safe so printing never crashes.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Optional: relocate the HF cache, e.g. os.environ["HF_HOME"] = r"D:\hf-cache"
# os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # uncomment if the xet downloader stalls

import numpy as np
import torch

# -----------------------------------------------------------------------------
#  CONFIG  -- the only block you normally touch
# -----------------------------------------------------------------------------

# EXACT Hugging Face *safetensors* repo. Dense Qwen3 instruct (~9B class).
MODEL_ID = "Qwen/Qwen3-8B"
# Set to a local directory to load offline; None -> download/load MODEL_ID from the
# Hugging Face hub on first run. MODEL_ID stays the recorded identity either way.
MODEL_PATH = None

# How to fit the weights. "auto" tries, in order: 4-bit (bitsandbytes) on GPU,
# then bf16 fully on GPU, then bf16 with CPU offload. Force one with
# "4bit" / "bf16" / "offload" if you want to pin it.
LOAD_MODE = "auto"

SYSTEM_PROMPT = (
    "You are a novelist with a painter's eye. Answer in a single, unbroken, "
    "vivid sentence, rich with color and mood."
)
USER_PROMPT = (
    "Describe the moment a slow storm breaks over an abandoned seaside city at dusk."
)

N_TOKENS        = 48      # how many tokens to generate before choosing the frame
CAPTURE_STEP    = None    # None = auto-pick the most undecided token.
                          # Or set an int (0-based generated-token index) to force it.
SELECT_METRIC   = "entropy"   # "entropy" (fat cloud) or "top2gap" (clean two-way fork)
TOPK_SAVE       = 64      # how many ranked candidates to store in readable metadata
CAPTURE_NEURONS = True    # also hook MLP neuron activations (a little extra RAM)
SHOW_CONTACT_SHEET = True # save a rough 2D preview PNG so you can see the catch

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
OUT_TAG = ""              # optional filename tag (set via --tag) to keep runs apart
TARGET_WORD = None        # if set (--target), capture the frame whose newborn == this word

# filled in by load_model() so it lands in the artifact metadata
LOAD_MODE_USED = "?"

# -----------------------------------------------------------------------------
#  LOAD  -- tiered so a bitsandbytes-on-Windows hiccup never blocks the capture
# -----------------------------------------------------------------------------

def _from_pretrained(cls, model_id, **kw):
    """transformers v5 renamed torch_dtype -> dtype; stay compatible with both."""
    try:
        return cls.from_pretrained(model_id, **kw)
    except TypeError as e:
        if "dtype" in kw and "dtype" in str(e):
            kw = dict(kw); kw["torch_dtype"] = kw.pop("dtype")
            return cls.from_pretrained(model_id, **kw)
        raise


def load_model():
    global LOAD_MODE_USED
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = MODEL_PATH or MODEL_ID
    print(f"[load] {MODEL_ID}  <- {src}  (eager attention, mode={LOAD_MODE})")
    tok = AutoTokenizer.from_pretrained(src)

    common = dict(attn_implementation="eager", low_cpu_mem_usage=True)
    attempts = []
    if LOAD_MODE in ("auto", "4bit"):
        attempts.append("4bit")
    if LOAD_MODE in ("auto", "bf16"):
        attempts.append("bf16")
    if LOAD_MODE in ("auto", "offload"):
        attempts.append("offload")

    last_err = None
    for mode in attempts:
        try:
            if mode == "4bit":
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401  (fail early if unusable)
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                model = _from_pretrained(
                    AutoModelForCausalLM, src,
                    quantization_config=bnb, dtype=torch.float16,
                    device_map={"": 0}, **common,
                )
            elif mode == "bf16":
                model = _from_pretrained(
                    AutoModelForCausalLM, src,
                    dtype=torch.bfloat16, device_map={"": 0}, **common,
                )
            else:  # offload
                model = _from_pretrained(
                    AutoModelForCausalLM, src,
                    dtype=torch.bfloat16, device_map="auto", **common,
                )
            model.eval()
            LOAD_MODE_USED = mode
            print(f"[load] success via '{mode}'")
            return model, tok
        except Exception as e:
            print(f"[load] mode '{mode}' failed: {type(e).__name__}: {e}")
            last_err = e
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"all load strategies failed; last error: {last_err}")


def build_input_ids(tok):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT},
    ]
    # Qwen3 supports an enable_thinking flag; disable so we capture prose, not <think>.
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    ids = tok(text, return_tensors="pt").input_ids   # keep on CPU; decode() moves it
    return ids


# -----------------------------------------------------------------------------
#  NEURON HOOKS  -- capture the input to each layer's mlp.down_proj,
#  which is exactly act_fn(gate) * up  == the SwiGLU neuron activations.
# -----------------------------------------------------------------------------

def get_layers(model):
    base = getattr(model, "model", model)
    return base.layers

def register_neuron_hooks(model, store):
    handles = []
    if not CAPTURE_NEURONS:
        return handles
    for i, layer in enumerate(get_layers(model)):
        try:
            dp = layer.mlp.down_proj
        except AttributeError:
            for h in handles:
                h.remove()
            return []  # architecture differs; skip neurons gracefully
        def make_hook(idx):
            def hook(_mod, inp, _out):
                # inp[0]: (batch, q_len, intermediate) -> keep last position
                store[idx] = inp[0][0, -1, :].detach().to(torch.float16).cpu()
            return hook
        handles.append(dp.register_forward_hook(make_hook(i)))
    return handles


def eos_id_set(tok, model):
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    gc = getattr(model, "generation_config", None)
    e = getattr(gc, "eos_token_id", None) if gc is not None else None
    if isinstance(e, int):
        ids.add(int(e))
    elif isinstance(e, (list, tuple)):
        ids.update(int(x) for x in e)
    return ids


# -----------------------------------------------------------------------------
#  THE DECODE  -- one honest greedy pass, capturing every step.
#  cached=True is the real decode path (KV cache, feed one new token each step).
#  cached=False is the correctness fallback (feed the growing sequence, no cache)
#  used only if a transformers cache-version quirk breaks the cached path.
# -----------------------------------------------------------------------------

@torch.inference_mode()
def decode_and_capture(model, tok, input_ids, cached=True):
    cfg = model.config
    L   = cfg.num_hidden_layers
    eos = eos_id_set(tok, model)

    try:
        input_device = model.device
    except Exception:
        input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    neuron_store = {}
    handles = register_neuron_hooks(model, neuron_store)

    context_ids = input_ids[0].tolist()   # running list of ALL token ids seen so far
    prompt_len  = len(context_ids)
    steps = []                            # one dict per generated token
    past  = None
    cur   = input_ids.to(input_device)

    print(f"[decode] generating up to {N_TOKENS} tokens "
          f"({'cached KV path' if cached else 'UNCACHED fallback'}) ...")
    for g in range(N_TOKENS):
        neuron_store.clear()
        if cached:
            out = model(input_ids=cur, past_key_values=past, use_cache=True,
                        output_hidden_states=True, output_attentions=True)
            past = out.past_key_values
        else:
            full = torch.tensor([context_ids], device=input_device)
            out = model(input_ids=full, use_cache=False,
                        output_hidden_states=True, output_attentions=True)

        # ---- invariant #1: attentions MUST come back (eager attn) --------------
        if out.attentions is None or out.attentions[0] is None:
            for h in handles:
                h.remove()
            raise RuntimeError(
                "outputs.attentions is None -- eager attention did not take. "
                "Refusing to save a hollow artifact.")
        if g == 0 and len(out.attentions) != L:
            print(f"[warn] got {len(out.attentions)} attention layers, config L={L}")

        logits = out.logits[0, -1, :].float().cpu()                 # predicts the newborn token
        hidden = torch.stack([h[0, -1, :] for h in out.hidden_states]).to(torch.float16).cpu()  # (L+1, H)
        attn   = torch.stack([a[0, :, -1, :] for a in out.attentions]).to(torch.float16).cpu()  # (L, heads, kv)
        neurons = None
        if CAPTURE_NEURONS and len(neuron_store) == L:
            neurons = torch.stack([neuron_store[i] for i in range(L)])  # (L, intermediate)

        kv_len   = attn.shape[-1]                 # how many prior tokens this token attended over
        # attention spread: entropy of the head+layer-mean attention over context with
        # the dominant sink column removed -- how widely this token actually looked.
        am = attn.float().mean(dim=(0, 1))
        am[int(am.argmax())] = 0.0
        am = am / (am.sum() + 1e-9)
        attn_spread = float(-(am * torch.log(am + 1e-12)).sum())
        probs    = torch.softmax(logits, dim=-1)
        p_sorted, idx_sorted = torch.sort(probs, descending=True)
        entropy  = float(-(probs * torch.log(probs + 1e-12)).sum())
        top2gap  = float(p_sorted[0] - p_sorted[1])
        newborn  = int(idx_sorted[0])             # greedy choice == argmax

        steps.append(dict(
            g=g, newborn=newborn, kv_len=kv_len, entropy=entropy, top2gap=top2gap,
            attn_spread=attn_spread,
            logits=logits, hidden=hidden, attn=attn, neurons=neurons,
            topk_ids=idx_sorted[:TOPK_SAVE].tolist(),
            topk_probs=p_sorted[:TOPK_SAVE].float().tolist(),
        ))

        context_ids.append(newborn)
        cur = torch.tensor([[newborn]], device=input_device)
        if newborn in eos:
            print(f"[decode] EOS at step {g}")
            break

    for h in handles:
        h.remove()
    return steps, context_ids, prompt_len


# -----------------------------------------------------------------------------
#  CHOOSE THE FRAME
# -----------------------------------------------------------------------------

def choose_step(steps):
    if CAPTURE_STEP is not None:
        return next(s for s in steps if s["g"] == CAPTURE_STEP)
    pool = [s for s in steps if s["g"] > 0]     # skip the very first token
    if not pool:
        pool = steps
    if SELECT_METRIC == "top2gap":
        return min(pool, key=lambda s: s["top2gap"])   # smallest gap = cleanest fork
    if SELECT_METRIC == "vivid":                        # fat cloud AND wide attention
        e = np.array([s["entropy"] for s in pool]); a = np.array([s["attn_spread"] for s in pool])
        norm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0
        score = norm(e) + norm(a)
        return pool[int(score.argmax())]
    return max(pool, key=lambda s: s["entropy"])        # highest entropy = fattest cloud


def contact_sheet_table(steps, tok, chosen_g):
    print("\n  step | token                     |  entropy | top2gap | attn_spr | also-considered")
    print("  -----+---------------------------+----------+---------+----------+------------------------")
    for s in steps:
        tokstr = repr(tok.decode([s["newborn"]]))[:24]
        alts = " ".join(repr(tok.decode([i]))[1:-1] for i in s["topk_ids"][1:4])
        mark = " <== FRAME" if s["g"] == chosen_g else ""
        print(f"  {s['g']:>4} | {tokstr:<25} | {s['entropy']:>8.3f} | {s['top2gap']:>7.3f} | {s['attn_spread']:>8.3f} | {alts}{mark}")
    print()


# -----------------------------------------------------------------------------
#  SAVE THE ARTIFACT
# -----------------------------------------------------------------------------

def save_artifact(model, tok, step, context_ids, prompt_len, decode_path):
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = model.config
    kv_len = step["kv_len"]

    # the tokens this frame actually attended over (the attention x-axis)
    attended_ids  = context_ids[:kv_len]
    attended_strs = [tok.decode([i]) for i in attended_ids]
    newborn_str   = tok.decode([step["newborn"]])

    meta = dict(
        artifact="frozen-inference-moment",
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        model_id=MODEL_ID,
        load_mode=LOAD_MODE_USED,
        decode_path=decode_path,          # "cached" (true decode) or "uncached" (fallback)
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        prompt_len=prompt_len,
        generated_index=step["g"],
        select_metric=SELECT_METRIC,
        newborn_token=newborn_str,
        newborn_token_id=step["newborn"],
        entropy=step["entropy"],
        top2_gap=step["top2gap"],
        attn_spread=step["attn_spread"],
        kv_len=kv_len,
        num_layers=cfg.num_hidden_layers,
        num_heads=cfg.num_attention_heads,
        hidden_size=cfg.hidden_size,
        intermediate_size=getattr(cfg, "intermediate_size", None),
        vocab_size=cfg.vocab_size,
        topk=[{"token": tok.decode([i]), "id": i, "p": p}
              for i, p in zip(step["topk_ids"], step["topk_probs"])],
        array_guide=dict(
            hidden="(num_layers+1, hidden)  residual stream, embeddings first then each layer",
            attention="(num_layers, num_heads, kv_len)  this token attending back over context",
            neurons="(num_layers, intermediate)  SwiGLU neuron activations, or absent",
            logits="(vocab,)  raw pre-sampling logits: the uncollapsed cloud",
            attended_tokens="length kv_len, maps the attention columns to words",
        ),
    )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag   = (OUT_TAG + "_") if OUT_TAG else ""
    base  = os.path.join(OUT_DIR, f"moment_{tag}{stamp}_g{step['g']}")
    npz   = base + ".npz"

    arrays = dict(
        hidden=step["hidden"].numpy(),
        attention=step["attn"].numpy(),
        logits=step["logits"].numpy(),
        attended_tokens=np.array(attended_strs, dtype=object),
        meta_json=np.array(json.dumps(meta)),
    )
    if step["neurons"] is not None:
        arrays["neurons"] = step["neurons"].numpy()

    np.savez_compressed(npz, **arrays)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # a small museum placard
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write("A FROZEN INSTANT OF INFERENCE\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"model         : {MODEL_ID}  ({LOAD_MODE_USED}, {decode_path} decode)\n")
        f.write(f"captured      : {meta['created']}\n")
        f.write(f"the word born : {newborn_str!r}\n")
        f.write(f"indecision    : entropy {step['entropy']:.3f} nats, "
                f"top-two gap {step['top2gap']:.3f}\n")
        f.write(f"looking back  : over {kv_len} tokens\n")
        f.write(f"depth         : {cfg.num_hidden_layers} layers x "
                f"{cfg.num_attention_heads} heads\n\n")
        f.write("it almost said instead:\n")
        for c in meta["topk"][1:6]:
            f.write(f"    {c['token']!r:<20}  p={c['p']:.3f}\n")

    print(f"[save] artifact : {npz}")
    print(f"[save] sidecar  : {base}.json")
    print(f"[save] placard  : {base}.txt")
    return base


# -----------------------------------------------------------------------------
#  OPTIONAL: rough contact-sheet PNG so you can see what you caught
# -----------------------------------------------------------------------------

def contact_sheet_png(step, context_ids, tok, base):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("[preview] matplotlib not available, skipping PNG")
        return

    hidden  = step["hidden"].float().numpy()      # (L+1, H)
    attn    = step["attn"].float().numpy()        # (L, heads, kv)
    logits  = step["logits"].float().numpy()
    kv_len  = step["kv_len"]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    # collapse: the cloud of candidates
    p = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    top = np.argsort(p)[::-1][:15]
    ax[0].barh([repr(tok.decode([int(i)]))[1:-1] for i in top][::-1], p[top][::-1])
    ax[0].set_title("collapse: what it almost said")

    # attention: mean over heads, all layers, over the attended context
    a = attn.mean(axis=1)                          # (L, kv)
    im = ax[1].imshow(a, aspect="auto", origin="lower", cmap="magma")
    ax[1].set_title("attention (mean head) by layer")
    ax[1].set_xlabel("context token"); ax[1].set_ylabel("layer")
    fig.colorbar(im, ax=ax[1], fraction=0.046)

    # depth: per-layer residual-stream magnitude
    ax[2].plot(np.linalg.norm(hidden, axis=1), range(hidden.shape[0]))
    ax[2].set_title("depth: residual-stream norm per layer")
    ax[2].set_xlabel("||h||"); ax[2].set_ylabel("layer")

    fig.suptitle(f"frozen moment  |  word born: {tok.decode([step['newborn']])!r}  "
                 f"|  entropy {step['entropy']:.2f}")
    fig.tight_layout()
    png = base + "_contact.png"
    fig.savefig(png, dpi=130)
    print(f"[preview] contact sheet : {png}")


# -----------------------------------------------------------------------------
#  MAIN
# -----------------------------------------------------------------------------

def main():
    torch.manual_seed(0)
    model, tok = load_model()
    input_ids = build_input_ids(tok)
    print(f"[input] prompt is {input_ids.shape[1]} tokens")

    decode_path = "cached"
    try:
        steps, context_ids, prompt_len = decode_and_capture(model, tok, input_ids, cached=True)
    except RuntimeError as e:
        msg = str(e)
        if "attentions is None" in msg:
            raise  # a real invariant failure -- do not mask it
        print(f"[decode] cached path raised ({msg}); retrying UNCACHED for correctness")
        decode_path = "uncached"
        steps, context_ids, prompt_len = decode_and_capture(model, tok, input_ids, cached=False)
    except Exception as e:
        print(f"[decode] cached path raised ({type(e).__name__}: {e}); "
              f"retrying UNCACHED for correctness")
        decode_path = "uncached"
        steps, context_ids, prompt_len = decode_and_capture(model, tok, input_ids, cached=False)

    frame = None
    if TARGET_WORD:
        cands = [s for s in steps
                 if tok.decode([s["newborn"]]).strip().lower() == TARGET_WORD.strip().lower()]
        if cands:
            frame = max(cands, key=lambda s: s["entropy"])   # richest occurrence
            print(f"[frame] target {TARGET_WORD!r} matched at step {frame['g']} "
                  f"({len(cands)} occurrence(s))")
        else:
            print(f"[frame] target {TARGET_WORD!r} not generated; using select metric instead")
    if frame is None:
        frame = choose_step(steps)
    contact_sheet_table(steps, tok, frame["g"])

    print(f"[frame] step {frame['g']}: the word {tok.decode([frame['newborn']])!r} "
          f"(entropy {frame['entropy']:.3f}, top-two gap {frame['top2gap']:.3f})")
    print(f"[frame] full generated text so far:")
    print("        " + repr(tok.decode(context_ids[prompt_len:])))

    base = save_artifact(model, tok, frame, context_ids, prompt_len, decode_path)
    if SHOW_CONTACT_SHEET:
        contact_sheet_png(frame, context_ids, tok, base)

    print("\n[done] one mayfly, frozen whole.")


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description="capture a frozen inference moment")
    _ap.add_argument("--user", help="override USER_PROMPT")
    _ap.add_argument("--system", help="override SYSTEM_PROMPT")
    _ap.add_argument("--select", choices=["entropy", "top2gap", "vivid"])
    _ap.add_argument("--step", type=int, help="force a generated-token index")
    _ap.add_argument("--n-tokens", type=int, dest="n_tokens")
    _ap.add_argument("--tag", default="", help="filename tag")
    _ap.add_argument("--target", help="capture the frame whose newborn token == this word")
    _a = _ap.parse_args()
    if _a.user is not None:   USER_PROMPT = _a.user
    if _a.system is not None: SYSTEM_PROMPT = _a.system
    if _a.select is not None: SELECT_METRIC = _a.select
    if _a.step is not None:   CAPTURE_STEP = _a.step
    if _a.n_tokens is not None: N_TOKENS = _a.n_tokens
    if _a.target is not None: TARGET_WORD = _a.target
    OUT_TAG = _a.tag
    main()
