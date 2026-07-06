# SPEC — Frozen Inference Moment

*Capturing one token's complete interior, mid-computation, as a high-resolution museum artifact for later visualization and 3D printing.*

---

## 0. Agent operating instructions

You are a coding agent running on the author's own machine (Windows 11, NVIDIA GPU, prior ML tooling already installed, Hugging Face auth likely already configured). This document is your **complete brief**. It contains the intent, the conceptual grounding, the exact technical contract, the reference implementation, and the acceptance tests. You should not need to ask the author to re-explain the goal.

Your job, in order:

1. **Preflight** the environment (Section 5). Confirm GPU/VRAM, Python, and the dependency stack. Resolve `MODEL_ID` to a real Hugging Face *safetensors* repo (Section 5.3) — the working name "Qwen3.5-9B" is **unverified**; confirm it exists and is accessible, and if not, substitute the nearest available Qwen instruct model and record the actual id used.
2. **Create or verify** the capture script (Appendix A is a known-good starting point; adapt it to whatever the real environment requires — version quirks, model id, VRAM).
3. **Run** one capture.
4. **Verify** the artifact against the acceptance criteria (Section 9). Actually load the produced `.npz` back and check shapes and invariants; do not assume success from a clean exit.
5. **Report** back to the author: the chosen token, its entropy and top-5 alternatives, the file paths, and the contact-sheet preview.

Operate autonomously. Install missing dependencies, resolve model/version issues, and fix environment problems yourself. Only surface a decision to the author if it is genuinely ambiguous (e.g., which of several installed Qwen models to use) or if a hard blocker cannot be resolved (e.g., no model that fits in VRAM).

This is a **capture** task, not a training task. Nothing here modifies model weights. It is read-only with respect to the model and write-only with respect to a local `captures/` output folder.

---

## 1. The intent (North Star)

Think of a photographer capturing a dancer at the apex of a leap. He does not need to *watch* the leap in real time; he needs one perfectly composed frozen frame he can later enlarge, frame, and hang. The subject barely matters. The composition of that single frozen instant is everything.

We are doing the same to a language model. We want to catch it **in the act of computing a single token** — mid-forward-pass, at the instant before it commits to a word — and freeze that instant's *entire internal state* to disk at full resolution. The result is a museum artifact: one frozen moment of a mind computing one word, rich enough to later visualize and transpose into a physical 3D print.

We do **not** need to view inference live. We need the negative: one honest, complete, high-resolution capture, saved for later.

The author cares about the **aesthetic of the interior** (the shape of the captured computation) far more than about the prompt or its content. Prompt choice exists only to produce a *visually rich* frozen moment.

---

## 2. Conceptual grounding (why the design is what it is)

Read this so your implementation decisions are principled rather than arbitrary.

- **The unit of computation is the token, not the "turn."** A reply of N tokens is N *independent* forward passes stitched into something that reads as one utterance. The "turn," the `<think>` tags, the EOS token, the chat format — all of it is scaffolding painted onto a single autoregressive next-token stream. The model never experiences a turn. It experiences one forward pass, produces one token, and that pass's transient state is overwritten by the next.

- **Each forward pass is the "mayfly."** Its transient interior — the residual stream, the attention patterns, the MLP neuron activations — is created and destroyed *once per token*. The only things that persist from one pass to the next are (a) the emitted tokens, now appended to the input as plain text, and (b) the KV cache, which is just the cached residue of prior passes. There is no persistent "train of thought" living in the substrate; the thought lives in the text, and each token is birthed by a momentary computation that reads the whole context, contributes one word, and vanishes.

- **The "uncollapsed" instant is the logit distribution right before sampling.** In a single forward pass the model computes a full probability distribution over the entire vocabulary — the whole cloud of possible next words — and then sampling collapses it to one. That pre-sampling cloud is the aesthetic heart of the capture: *all potential, no commitment.*

- **We capture ONE such instant (one token), honestly.** "Honestly" means we capture it during a **real autoregressive decode with a live KV cache** — the exact computation that happens during normal generation — not by re-feeding the whole sequence and reading off a position, and not by recomputing the token in isolation. (Logits are provably *not* bit-identical between the batched/prefill path and the single-token decode path; for a museum artifact the capture must be the real event.)

- **Three views the artifact must support** (this drives the schema in Section 8):
  - **Depth** — the residual stream as it flows through every layer: how the internal representation of the next word sharpens or shifts with depth.
  - **Attention** — every head's focus map: which prior tokens this token was looking at while it computed.
  - **Collapse** — the full logit vector: the cloud of candidates before one was chosen.
  - **(Bonus) Neurons** — the per-layer MLP (SwiGLU) activations: the interior firing.

---

## 3. Scope

- **In scope now (Phase 1):** produce one honest, complete, verified capture of a single token's full interior, saved as a single portable artifact, plus a rough 2D "contact sheet" preview to confirm the catch.
- **In scope, lightweight (Phase 2):** iterate the prompt / selection metric to land a *striking* frozen moment (the contact sheet supports this directly).
- **Out of scope now (Phase 3, a separate future task):** the real visualization and the 3D transposition/print. The artifact schema (Section 8) is the handshake to that future work; get the schema right and Phase 3 can be built cold from the file. See Appendix B for forward notes only.

---

## 4. Definition of done (Phase 1)

A run is complete when all of the following hold:

- The script runs end-to-end on the real machine and exits cleanly.
- It produces, in `captures/`: a `moment_*.npz` artifact, a `moment_*.json` sidecar, a `moment_*.txt` placard, and (if matplotlib is present) a `moment_*_contact.png` preview.
- The produced `.npz`, when loaded back, passes every invariant in Section 9.
- The contact sheet visibly shows a candidate **cloud** (several competing tokens), a **layered attention heatmap**, and a **residual-norm curve**.
- The agent reports the chosen token, its entropy, its top-5 alternatives, and the file paths.

---

## 5. Preflight (confirm before running)

### 5.1 Hardware / OS
- Windows 11, NVIDIA GPU. Confirm the GPU model and VRAM (`nvidia-smi`). Expected ~12 GB (RTX 4070 Ti). A ~9B model in 4-bit occupies roughly 5–6 GB; single-token forwards over a short context are tiny, so eager attention is comfortable at 12 GB.

### 5.2 Python stack
Confirm/install recent versions: `torch` (CUDA build matching the installed driver), `transformers`, `accelerate`, `bitsandbytes`, and optionally `matplotlib` for the contact sheet. `numpy` is required. If any are missing, install them.

### 5.3 Model resolution (important)
- `MODEL_ID` must point to a Hugging Face **safetensors** repo. A **GGUF** file (LM Studio / llama.cpp) will **not** work with this script — it uses the HF transformers weights.
- The name "Qwen3.5-9B-Instruct" in the config is a placeholder and **may not be the exact repo string**. Confirm the real id. If it is unavailable or gated without access, substitute the nearest available Qwen instruct model (any Qwen instruct produces essentially the same interior aesthetic) and **record the actual id in the artifact metadata**.
- If the model is gated, confirm Hugging Face auth is present (e.g., `huggingface-cli whoami` or an `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` in the environment).

### 5.4 Disk
- Confirm a writable output location. Each artifact is small (a few MB). Captures go to `captures/` next to the script.

---

## 6. Hard technical invariants (do not violate)

These are the load-bearing correctness constraints. Several are silent failure modes.

1. **Eager attention is mandatory.** Attention weights are only returned when the model runs with `attn_implementation="eager"`. The fast paths (SDPA, FlashAttention) silently return `None` for attentions and you would capture nothing. Set eager, and **verify early** that `outputs.attentions is not None`; if it is `None`, abort with a clear message rather than saving a hollow artifact.

2. **Real autoregressive KV-cache decode.** Generate token-by-token, passing `past_key_values` forward and feeding only the newly generated token each step (prefill the prompt once). Do not re-feed the whole sequence each step, and do not recompute the captured token in isolation. The capture must reflect the true decode-path computation.

3. **Deterministic greedy decoding.** Use `argmax` (greedy), no sampling. This makes the run reproducible: a re-run reproduces the identical decode, so the author can inspect the contact-sheet table and, if desired, force `CAPTURE_STEP` to a different frame and re-run to catch exactly that one.

4. **Capture raw, full-vocabulary, pre-sampling logits.** Save the entire logit vector (all `vocab_size` values), taken *before* any sampler/warper is applied. Do not save only top-k, and do not save post-sampling "scores." Top-k is derived for readable metadata only.

5. **Capture the true decode-step internals for the chosen token.** The residual stream, attentions, and neuron activations saved must be from the same forward pass whose final position predicts the captured (newborn) token.

6. **Single portable artifact.** Primary output is one `.npz` containing all arrays plus embedded JSON metadata, accompanied by a human-readable `.json` sidecar and a `.txt` placard. Big arrays stored as `float16`; the logit vector stored as `float32`. Every attention column must be mappable to a real token via a stored `attended_tokens` array.

---

## 7. Capture algorithm (unambiguous)

1. Load tokenizer and model (4-bit via bitsandbytes, `torch_dtype=float16`, `device_map={"":0}`, `attn_implementation="eager"`, `model.eval()`).
2. Build the prompt via the chat template (system + user, `add_generation_prompt=True`). For Qwen3, disable thinking (`enable_thinking=False`) so prose is captured, not `<think>` scaffolding; if the template does not accept that kwarg, ignore it.
3. Maintain `context_ids`, the running list of **all** token ids seen (prompt + everything generated so far).
4. (Optional) Register forward hooks on each layer's `mlp.down_proj` to capture its **input** — which equals `act_fn(gate) * up`, i.e. the SwiGLU neuron activations of dimension `intermediate_size`. Keep only the last position each step. Degrade gracefully (skip neurons) if the module path differs.
5. Decode loop, up to `N_TOKENS` steps. At each step:
   - Forward with `past_key_values`, `use_cache=True`, `output_hidden_states=True`, `output_attentions=True`.
   - From the **last position**: raw `logits` (float32, CPU); `hidden` stacked over layers → shape `(num_layers+1, hidden)` (float16, CPU); `attn` stacked over layers → shape `(num_layers, num_heads, kv_len)` (float16, CPU); `neurons` stacked over layers → shape `(num_layers, intermediate)` if captured.
   - Record `kv_len` (= number of tokens attended over), `entropy` and `top2gap` of the softmaxed logits, the greedy `newborn` token id, and the top-`TOPK_SAVE` ids+probs.
   - Append `newborn` to `context_ids`; feed only `[[newborn]]` next iteration; stop on EOS.
6. Remove hooks.
7. Select the frame (Section 7.1).
8. Save the artifact (Section 8) and, if enabled, the contact-sheet PNG.

### 7.1 Frame selection
- If `CAPTURE_STEP` is set, use that generated-token index.
- Otherwise auto-select from steps after the first: `SELECT_METRIC = "entropy"` picks the **highest-entropy** token (fattest candidate cloud, the default aesthetic); `"top2gap"` picks the **smallest top-two gap** (cleanest two-way fork).
- Always print a contact-sheet **table** of every generated token (index, token, entropy, top-two gap, a few runner-up words, and which one was chosen) so the author can pick a different frame and re-run.

---

## 8. Artifact schema (the contract for downstream work)

Primary file: `captures/moment_<timestamp>_g<index>.npz` (compressed). Arrays:

| key | shape | dtype | meaning |
|-----|-------|-------|---------|
| `hidden` | `(num_layers + 1, hidden_size)` | float16 | Residual stream at the captured token, embeddings first, then the output of each layer. The **depth** axis. |
| `attention` | `(num_layers, num_heads, kv_len)` | float16 | This token attending back over the context. Per layer, per head. The **attention** view. Each row over `kv_len` is a softmax (sums to ~1). |
| `neurons` | `(num_layers, intermediate_size)` | float16 | SwiGLU neuron activations per layer (present only if `CAPTURE_NEURONS` and the arch matched). The interior **firing**. |
| `logits` | `(vocab_size,)` | float32 | Raw pre-sampling logits: the uncollapsed **cloud**. |
| `attended_tokens` | `(kv_len,)` | unicode/object | Decoded string for each attention column, so attention maps to real words. |
| `meta_json` | scalar | string | Full metadata as a JSON string, embedded so the `.npz` is self-describing. |

Sidecar `moment_*.json` mirrors the metadata in readable form and includes: `model_id`, both prompts, `generated_index`, `newborn_token` (+id), `entropy`, `top2_gap`, `kv_len`, `num_layers`, `num_heads`, `hidden_size`, `intermediate_size`, `vocab_size`, the top-`TOPK_SAVE` candidates as `{token, id, p}`, an `array_guide`, and a `created` timestamp. Also record which decode path was actually used (cached vs. uncached) if any fallback was taken.

Placard `moment_*.txt` is a short human-readable "museum label": the word born, its indecision (entropy, top-two gap), how many tokens it looked back over, the layer/head counts, and the words it almost said instead.

---

## 9. Acceptance criteria (verify by loading the artifact back)

Do not trust a clean exit. Load the produced `.npz` and confirm:

1. **Shapes match config.** `hidden` is `(L+1, H)`; `attention` is `(L, heads, kv_len)`; `logits` is `(vocab,)`; `neurons`, if present, is `(L, intermediate)`. `L`, `heads`, `H`, `intermediate`, `vocab` all equal the model config.
2. **Attention is real softmax.** For a sample of (layer, head) pairs, `attention[layer, head, :].sum()` ≈ 1.0 (tolerance ~1e-2 given float16). This confirms genuine attention weights were captured, not zeros/None.
3. **Honest decode indexing.** `kv_len == prompt_len + generated_index`. This confirms the token was captured at its true position in the real decode path.
4. **Meaningful indecision.** `entropy > 0`, and for an auto-selected frame the entropy should be visibly higher than that of a confident token elsewhere in the run (spot-check via the contact-sheet table).
5. **Token mapping intact.** `len(attended_tokens) == kv_len`, and the strings decode to sensible context words.
6. **Preview sanity.** The contact PNG (if produced) shows: a collapse bar chart with **several** competing candidates (not one lone bar), an attention heatmap with visible structure across layers, and a residual-norm curve across depth.

Report the results of these checks, not just "it ran."

---

## 10. Known pitfalls & fallbacks

- **SDPA/Flash silently drop attentions.** The single most likely silent failure. Must use `attn_implementation="eager"`; verify `outputs.attentions` is not `None` on the first pass.
- **bitsandbytes on Windows.** Requires a recent `bitsandbytes` with Windows wheels. If 4-bit load fails: try 8-bit; or CPU-offload some layers via `device_map="auto"` + `max_memory` (slower, but hooks and attentions still work); or, as a last resort for the aesthetic, use a smaller Qwen instruct that fits in `float16` on 12 GB. Record whatever was used.
- **transformers cache-object variance across versions.** Passing `outputs.past_key_values` back should work (DynamicCache or legacy tuple). If a version demands `cache_position` and errors, fall back to feeding the growing full sequence **without** cache for correctness — but note in metadata that the uncached path was used, since its logits differ slightly from the true cached decode. Prefer the cached path.
- **Model naming / gating.** Resolve `MODEL_ID` to a real accessible safetensors repo; if substituting, record the actual id.
- **Thinking tokens.** Disable `enable_thinking` for Qwen3 so prose is captured; ignore if the template lacks the kwarg.
- **Tokenizer decode artifacts.** Single-id decodes may show leading spaces or byte fragments; keep them raw, do not "clean" them.
- **OOM.** Reduce `N_TOKENS`, shorten the prompt, or reduce context. Eager over a short context should be fine at 12 GB.

---

## 11. Config knobs (surface these at the top of the script)

`MODEL_ID`, `SYSTEM_PROMPT`, `USER_PROMPT`, `N_TOKENS`, `CAPTURE_STEP` (None = auto), `SELECT_METRIC` (`"entropy"` | `"top2gap"`), `TOPK_SAVE`, `CAPTURE_NEURONS`, `SHOW_CONTACT_SHEET`, `OUT_DIR`.

Defaults are tuned for a **visually rich** capture: a longer, vivid, descriptive prompt (so the attention view has a rich field of prior words) full of adjective/color/mood choices (so the collapse view is a fat cloud of near-synonym contenders rather than one confident spike), with auto-selection of the highest-entropy token in the generated span (catch it mid-air).

---

## 12. Deliverables

1. `capture_inference_moment.py` — created or verified against the real environment (Appendix A is a known-good, syntax-checked starting point).
2. `captures/moment_*.{npz,json,txt}` (+ `_contact.png` if matplotlib present) — one verified capture.
3. A short run report to the author: chosen token, entropy, top-5 alternatives, the full generated sentence, file paths, and the results of the Section 9 checks.

---

## Appendix A — Reference implementation (known-good starting point)

This script is syntax-checked and embodies every invariant above. Use it verbatim or adapt it to the real environment (model id, version quirks, VRAM). Update `MODEL_ID` first.

```python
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
#  Target rig: RTX 4070 Ti (12 GB), Windows 11, a ~9B Qwen in 4-bit.
# =============================================================================

import os, json, time, datetime
import numpy as np
import torch

# -----------------------------------------------------------------------------
#  CONFIG  -- the only block you normally touch
# -----------------------------------------------------------------------------

# Set this to the EXACT Hugging Face *safetensors* repo you have.
# NOTE: a GGUF file (LM Studio / llama.cpp) will NOT work here; this needs the
# HF transformers weights. Any Qwen instruct model gives a similar aesthetic.
MODEL_ID = "Qwen/Qwen3.5-9B-Instruct"   # <-- CHANGE to your exact repo id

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

# -----------------------------------------------------------------------------
#  LOAD
# -----------------------------------------------------------------------------

def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    print(f"[load] {MODEL_ID}  (4-bit, eager attention)")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="eager",   # REQUIRED: attentions are only returned in eager mode
    )
    model.eval()
    return model, tok


def build_input_ids(tok, model):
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
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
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
            return []  # architecture differs; skip neurons gracefully
        def make_hook(idx):
            def hook(_mod, inp, _out):
                # inp[0]: (batch, q_len, intermediate) -> keep last position
                store[idx] = inp[0][0, -1, :].detach().to(torch.float16).cpu()
            return hook
        handles.append(dp.register_forward_hook(make_hook(i)))
    return handles


# -----------------------------------------------------------------------------
#  THE DECODE  -- one honest greedy pass, capturing every step
# -----------------------------------------------------------------------------

@torch.inference_mode()
def decode_and_capture(model, tok, input_ids):
    cfg = model.config
    L   = cfg.num_hidden_layers
    eos = tok.eos_token_id

    neuron_store = {}
    handles = register_neuron_hooks(model, neuron_store)

    context_ids = input_ids[0].tolist()   # running list of ALL token ids seen so far
    steps = []                            # one dict per generated token
    past  = None
    cur   = input_ids

    print(f"[decode] generating up to {N_TOKENS} tokens ...")
    for g in range(N_TOKENS):
        out = model(
            input_ids=cur,
            past_key_values=past,
            use_cache=True,
            output_hidden_states=True,
            output_attentions=True,
        )
        past = out.past_key_values

        logits = out.logits[0, -1, :].float().cpu()                 # predicts the newborn token
        hidden = torch.stack([h[0, -1, :] for h in out.hidden_states]).to(torch.float16).cpu()  # (L+1, H)
        attn   = torch.stack([a[0, :, -1, :] for a in out.attentions]).to(torch.float16).cpu()  # (L, heads, kv)
        neurons = None
        if CAPTURE_NEURONS and len(neuron_store) == L:
            neurons = torch.stack([neuron_store[i] for i in range(L)])  # (L, intermediate)

        kv_len   = attn.shape[-1]                 # how many prior tokens this token attended over
        probs    = torch.softmax(logits, dim=-1)
        p_sorted, idx_sorted = torch.sort(probs, descending=True)
        entropy  = float(-(probs * torch.log(probs + 1e-12)).sum())
        top2gap  = float(p_sorted[0] - p_sorted[1])
        newborn  = int(idx_sorted[0])             # greedy choice == argmax

        steps.append(dict(
            g=g, newborn=newborn, kv_len=kv_len, entropy=entropy, top2gap=top2gap,
            logits=logits, hidden=hidden, attn=attn, neurons=neurons,
            topk_ids=idx_sorted[:TOPK_SAVE].tolist(),
            topk_probs=p_sorted[:TOPK_SAVE].float().tolist(),
        ))

        context_ids.append(newborn)
        cur = torch.tensor([[newborn]], device=model.device)
        if eos is not None and newborn == eos:
            print(f"[decode] EOS at step {g}")
            break

    for h in handles:
        h.remove()
    return steps, context_ids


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
    return max(pool, key=lambda s: s["entropy"])        # highest entropy = fattest cloud


def contact_sheet_table(steps, tok, chosen_g):
    print("\n  step | token                     |  entropy | top2gap | also-considered")
    print("  -----+---------------------------+----------+---------+--------------------------")
    for s in steps:
        tokstr = repr(tok.decode([s["newborn"]]))[:24]
        alts = " ".join(repr(tok.decode([i]))[1:-1] for i in s["topk_ids"][1:4])
        mark = " <== FRAME" if s["g"] == chosen_g else ""
        print(f"  {s['g']:>4} | {tokstr:<25} | {s['entropy']:>8.3f} | {s['top2gap']:>7.3f} | {alts}{mark}")
    print()


# -----------------------------------------------------------------------------
#  SAVE THE ARTIFACT
# -----------------------------------------------------------------------------

def save_artifact(model, tok, step, context_ids):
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
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        generated_index=step["g"],
        select_metric=SELECT_METRIC,
        newborn_token=newborn_str,
        newborn_token_id=step["newborn"],
        entropy=step["entropy"],
        top2_gap=step["top2gap"],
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
    base  = os.path.join(OUT_DIR, f"moment_{stamp}_g{step['g']}")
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
        f.write(f"model         : {MODEL_ID}\n")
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
    input_ids = build_input_ids(tok, model)
    print(f"[input] prompt is {input_ids.shape[1]} tokens")

    steps, context_ids = decode_and_capture(model, tok, input_ids)
    frame = choose_step(steps)
    contact_sheet_table(steps, tok, frame["g"])

    print(f"[frame] step {frame['g']}: the word {tok.decode([frame['newborn']])!r} "
          f"(entropy {frame['entropy']:.3f}, top-two gap {frame['top2gap']:.3f})")
    print(f"[frame] full generated text so far:")
    print("        " + repr(tok.decode(context_ids[input_ids.shape[1]:])))

    base = save_artifact(model, tok, frame, context_ids)
    if SHOW_CONTACT_SHEET:
        contact_sheet_png(frame, context_ids, tok, base)

    print("\n[done] one mayfly, frozen whole.")


if __name__ == "__main__":
    main()
```

---

## Appendix B — Forward notes for Phase 3 (visualization / 3D), out of scope now

Recorded only so the intent survives; do not build this in Phase 1.

The artifact's three views map naturally onto physical geometry:

- **Attention as 3D structure.** Lay the `kv_len` context tokens along one axis, stack the `num_layers` layers up the Z axis, and render attention strength as connective geometry (lines/tubes whose thickness or opacity is the weight) from the newborn token back to each context token, per layer. Heads can be color-channeled or faceted. This is the primary candidate for a striking 3D print: a solid whose shape is one instant of a mind deciding what to look at.
- **Depth as a spine.** The `hidden` residual stream (L+1 vectors) threads up the middle as the token's representation forms, e.g. a curve or ribbon whose cross-section encodes the state at each layer (norm, or a 2D projection of the hidden vector).
- **Collapse as the crown.** The `logits` cloud (top candidates) can cap the object — the superposition of possible next words, with the chosen one marked.
- **Neurons as texture.** The `neurons` array can drive surface detail or a separate per-layer firing pattern.

Export path for 3D: derive a mesh (e.g., via a Python mesh library) or a point/line set (e.g., a `.ply`/`.obj`/`.stl`) from the arrays, keeping the mapping from geometry back to tokens/layers documented so the physical object remains legible as a specific captured moment. All of this reads purely from the schema in Section 8; no re-capture is needed.

---

*End of spec.*
