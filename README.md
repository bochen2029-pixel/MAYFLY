# MAYFLY

*The complete interior of one thought, frozen and made visible.*

> To say a single word, a language model runs one silent computation — it reads everything written so far, lights up every layer, forms a cloud of possible next words, commits to one — and then throws that entire interior away. The next word is a new computation; the last one never happens again. **Each generated token is a mayfly: born and destroyed once.**
>
> MAYFLY catches one. It freezes a single token's whole interior *mid‑inference* — the attention, the residual stream, the neuron firing, the full pre‑sampling probability cloud — at full resolution, and renders it as museum‑quality art and a 3D‑printable sculpture.

![MAYFLY — the word 'love'](gallery/00_museum_love.jpg)

## What it captures

One honest autoregressive decode (real KV‑cache path, greedy, eager attention), stopped at the instant before a chosen token collapses out of superposition. From that single forward pass it saves, at full resolution:

- **Depth** — the residual stream as it flows through every layer
- **Attention** — every head's focus map back over the context
- **Collapse** — the entire logit vector: the uncollapsed cloud of candidate words
- **Firing** — the per‑layer SwiGLU neuron activations

…into one portable `.npz` artifact with an embedded, self‑describing schema. The full contract is in [`SPEC_frozen_inference_moment.md`](SPEC_frozen_inference_moment.md).

## The views

MAYFLY renders that one frozen instant several ways — all reading only the `.npz`:

| view | |
|---|---|
| **Contact sheet** — the candidate cloud, a layered attention heatmap, the depth curve | ![](gallery/08_contact_sheet.png) |
| **Attention cathedral** — context tokens ring the base, layers stack upward, attention fans out as glowing spokes | ![](gallery/06_attention_cathedral.png) |
| **Activation landscape** — the neuron firing as a SETI‑waterfall relief: depth runs away from you, neurons across, height = firing | ![](gallery/01_landscape_sea.jpg) |
| **Mountain / Globe** — the same terrain wrapped radially: deep layers to a summit, or a neural planet with a polar crown | ![](gallery/03_mountain.jpg) ![](gallery/04_globe.jpg) |
| **The Becoming Field** — a thin vector field showing where the interior is *headed* for the immediately‑next token | ![](gallery/05_becoming_field.jpg) |
| **Printable sculpture** — a single watertight solid (STL / 3MF / OBJ), plinth and engraved nameplate optional | ![](gallery/07_printable_solid.png) |

Full‑resolution stills live in [`gallery/`](gallery); a complete example artifact and its printable sculpture are in [`examples/`](examples).

## How it works

```bash
pip install -r requirements.txt          # plus a CUDA torch build for GPU (see below)
# Qwen/Qwen3-8B downloads from the Hugging Face hub on first run (~16 GB)

# 1 — capture one frozen moment (deterministic, reproducible)
python capture_inference_moment.py --user "Describe a slow storm breaking over an abandoned seaside city." --select vivid
#     or target an exact word:     --target love

# 2 — verify the artifact against every invariant (do not trust a clean exit)
python verify_artifact.py

# 3 — render it
python viz_3d.py        captures/moment_*.npz    # attention cathedral (+ interactive HTML + STL)
python landscape.py     captures/moment_*.npz    # activation landscape
python radial.py        captures/moment_*.npz    # mountain / caldera / globe
python printable_stl.py captures/moment_*.npz    # watertight printable solid (+ plinth + nameplate)
python placard.py       <clean_art>.jpg          # mount on a wall + engraved museum label
```

No GPU capture handy? Every renderer runs on the included artifact:

```bash
python landscape.py examples/frozen_moment_sea.npz
```

## Honest by construction

MAYFLY captures the **real event**, not a reconstruction. The load‑bearing invariants (all checked by `verify_artifact.py`):

- **Eager attention** — the only path that returns real attention weights; the run aborts rather than save a hollow artifact.
- **Real KV‑cache decode** — token‑by‑token with a live cache, feeding one new token per step; not a re‑fed sequence, not a recomputation in isolation.
- **Greedy & deterministic** — a re‑run reproduces the identical decode, so any frame is re‑catchable.
- **Full‑vocabulary, pre‑sampling logits** — the whole cloud, before any sampler or warper.

Where a visualization takes an aesthetic liberty — the loss‑landscape *look*, the exaggerated Becoming Field, a morph between independent passes — it says so on the label.

## Model

Built for a dense ~9B Qwen instruct model (`Qwen/Qwen3-8B`): every layer is real softmax attention over a SwiGLU MLP. Any Hugging Face **safetensors** instruct model gives the same interior aesthetic — but a **GGUF** file will not, because this needs the white‑box transformer internals (attention, hidden states, neuron activations), not a black‑box runner. Loads in 4‑bit by default (~5.5 GB VRAM) with automatic bf16 / CPU‑offload fallback.

## Place in the universe

A companion to [**The Whole Machine**](https://wholemachine.org) and [**The Unfinished Mirror**](https://finaltheoryofeverything.org). The Machine closes the loop; MAYFLY freezes one beat of it — and makes the interior of a machine mind visible, in light and in stone.

## License

MIT © 2026 Bo Chen. See [`LICENSE`](LICENSE).
