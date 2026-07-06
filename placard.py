#!/usr/bin/env python3
"""
Mount an artwork image on a spotlit gallery wall next to an engraved-style museum
placard. Usage:  python placard.py path/to/clean_art.jpg
"""
import sys, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

ART = sys.argv[1]
OUT = ART.rsplit(".", 1)[0] + "_museum.jpg"

FONTDIR = r"C:\Windows\Fonts"
def font(names, size):
    for n in names:
        p = os.path.join(FONTDIR, n)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

f_title = font(["georgiab.ttf", "arialbd.ttf"], 54)
f_sub   = font(["georgiai.ttf", "ariali.ttf"], 25)
f_meta  = font(["georgia.ttf",  "arial.ttf"],  23)
f_body  = font(["georgia.ttf",  "arial.ttf"],  22)
f_foot  = font(["georgiai.ttf", "ariali.ttf"], 20)

W, H = 2200, 1250
img = Image.new("RGB", (W, H), (20, 20, 22))

# soft gallery spotlight behind the art
spot = Image.new("L", (W, H), 0)
ImageDraw.Draw(spot).ellipse([80, 60, 1360, 1200], fill=75)
spot = spot.filter(ImageFilter.GaussianBlur(170))
img = Image.composite(Image.new("RGB", (W, H), (46, 46, 52)), img, spot)

# artwork: autocrop the black margin, resize to fit
art = Image.open(ART).convert("RGB")
bbox = ImageChops.difference(art, Image.new("RGB", art.size, (0, 0, 0))).getbbox()
if bbox:
    pad = 14
    art = art.crop((max(0, bbox[0]-pad), max(0, bbox[1]-pad),
                    min(art.width, bbox[2]+pad), min(art.height, bbox[3]+pad)))
scale = min(1150 / art.width, 880 / art.height)
art = art.resize((int(art.width*scale), int(art.height*scale)), Image.LANCZOS)

# thin gilt frame
fp = 8
fr = Image.new("RGB", (art.width + 2*fp, art.height + 2*fp), (150, 126, 72))
fr.paste(art, (fp, fp))
fw, fh = fr.size
ax, ay = 165, (H - fh) // 2

# drop shadow, then place the framed piece
sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
ImageDraw.Draw(sh).rectangle([ax+18, ay+22, ax+fw+18, ay+fh+22], fill=(0, 0, 0, 175))
img = Image.alpha_composite(img.convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(24))).convert("RGB")
img.paste(fr, (ax, ay))

# placard card
card_x = ax + fw + 95
card_w = W - card_x - 115
card_h = 660
card_y = ay + (fh - card_h) // 2
rad = 18
csh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
ImageDraw.Draw(csh).rounded_rectangle([card_x+10, card_y+16, card_x+card_w+10, card_y+card_h+16],
                                      radius=rad, fill=(0, 0, 0, 150))
img = Image.alpha_composite(img.convert("RGBA"), csh.filter(ImageFilter.GaussianBlur(22))).convert("RGB")
draw = ImageDraw.Draw(img)
draw.rounded_rectangle([card_x, card_y, card_x+card_w, card_y+card_h], radius=rad, fill=(238, 233, 222))

INK, GREY, RULE = (30, 28, 24), (96, 89, 79), (201, 191, 176)
pad = 48
tx, maxw = card_x + pad, card_w - 2*pad
ty = card_y + 50

def wrap(text, fnt):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= maxw:
            cur = t
        else:
            out.append(cur); cur = w
    if cur:
        out.append(cur)
    return out

def put(text, fnt, color, lh=1.34, gap=12):
    global ty
    for ln in wrap(text, fnt):
        draw.text((tx, ty), ln, font=fnt, fill=color)
        ty += int(fnt.size * lh)
    ty += gap

put("MAYFLY (LOVE)", f_title, INK, lh=1.06, gap=6)
put("Portrait of a language model at the instant of a single word", f_sub, GREY, gap=20)
draw.line([tx, ty, tx+maxw, ty], fill=RULE, width=2); ty += 22
put("Qwen3-8B,  2026", f_meta, INK, gap=3)
put("Neuron activations from one forward pass · false-color relief", f_meta, GREY, gap=3)
put("Digital, dimensions variable", f_meta, GREY, gap=20)
put("To utter a single word, a language model runs one silent computation and then discards it. "
    "This is one of them — stopped and made visible. The ridges are neurons firing, twelve "
    "thousand at each of thirty-six depths, at the instant the machine reached for “love” "
    "over “hold,” “be,” and “find.” It existed for a few thousandths of "
    "a second before the next word erased it.", f_body, INK, gap=20)
put("Captured live during generation. No two are alike.", f_foot, GREY)

img.save(OUT, quality=94)
print(OUT)
