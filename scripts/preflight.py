#!/usr/bin/env python3
"""Preflight: verify the dependency stack for the frozen-inference-moment capture."""
import importlib, sys

print(f"python     : {sys.version.split()[0]}  ({sys.executable})")

def check(mod, attr="__version__"):
    try:
        m = importlib.import_module(mod)
        v = getattr(m, attr, "?")
        print(f"{mod:<12}: {v}")
        return m
    except Exception as e:
        print(f"{mod:<12}: MISSING  ({type(e).__name__}: {e})")
        return None

np = check("numpy")
torch = check("torch")
check("transformers")
check("accelerate")
check("bitsandbytes")
check("matplotlib")

if torch is not None:
    print("-" * 50)
    print(f"torch.cuda.is_available : {torch.cuda.is_available()}")
    print(f"torch.version.cuda      : {torch.version.cuda}")
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(i)
        print(f"device                  : {props.name}")
        print(f"total VRAM              : {props.total_memory/1024**3:.2f} GiB")
        print(f"capability              : sm_{props.major}{props.minor}")
