"""
Run the trained model on a folder of images and SHOW the results.

    1. Put your images in the folder named below (IMAGES_DIR).
    2. Run:  python predict.py

Or point it somewhere else for one run:

    python predict.py cat-dog/test/cats

It builds one picture holding up to 10 images with the predicted class written
under each, saves it as predictions.png, and opens it in your image viewer.

This file deliberately does NOT import model.py. That file builds the
ImageFolder datasets at module level, so importing it would scan the whole
training set before printing a single prediction -- and would fail outright on
a machine that doesn't have the dataset. A prediction script only needs the
saved checkpoint.
"""

import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# >>> THE PATH: put your images in this folder <<<
# ---------------------------------------------------------------------------
IMAGES_DIR = Path(__file__).parent / "cat-dog/test"

CHECKPOINT = Path(__file__).parent / "cat_dog_resnet18.pth"
OUTPUT = Path(__file__).parent / "predictions.png"

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

# grid layout: 5 across, 2 down = 10 images in one window
COLS, ROWS = 5, 2
MAX_IMAGES = COLS * ROWS
CELL = 224          # each thumbnail is CELL x CELL
LABEL_H = 34        # strip under each thumbnail for the class name
PAD = 8

# The class names are NOT hardcoded here. model.py stores them inside the
# checkpoint, so this file can never disagree with training about which label
# is which -- the classic silent-mislabelling bug.

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# EXACTLY the eval transform from model.py -- same resize, same crop, same
# ImageNet normalization, no augmentation. If you change it there, change it
# here too: the model must see images preprocessed the way it was trained on,
# or predictions break silently, with no error to warn you.
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model():
    """Rebuild the network and load the BEST checkpoint into it."""
    ckpt = torch.load(CHECKPOINT, map_location=device)
    classes = ckpt["classes"]           # labels come from the checkpoint

    # weights=None -- we don't want the ImageNet weights, we're about to load
    # our own. But we still need the same shape, head included. This must be
    # the SAME architecture model.py trained, or load_state_dict fails.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model"])

    model = model.to(device)
    model.eval()        # never skip this -- batch-norm behaves differently

    print(f"checkpoint: epoch {ckpt['epoch']}, "
          f"validation accuracy {ckpt['valid_acc']:.1%}, "
          f"loss {ckpt['valid_loss']:.4f}")
    return model, classes


def predict(model, classes, img):
    """Return every class ranked, as [(class_name, probability), ...]."""
    # transform gives [3, 224, 224], but the model expects a BATCH,
    # so unsqueeze(0) makes it [1, 3, 224, 224].
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        # The model outputs raw scores, not percentages -- softmax converts
        # them. (model.py never needed this because CrossEntropyLoss does it
        # internally, but here we want a confidence we can read.)
        probs = torch.softmax(logits, dim=1)[0]

    conf, idx = probs.topk(len(classes))
    return [(classes[i], c.item()) for c, i in zip(conf, idx)]


def load_font(size):
    """Windows has Arial; fall back to whatever PIL can find."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_sheet(items):
    """items = [(PIL image, label, confidence)] -> one grid image."""
    rows = (len(items) + COLS - 1) // COLS
    width = COLS * CELL + (COLS + 1) * PAD
    height = rows * (CELL + LABEL_H) + (rows + 1) * PAD

    sheet = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    font = load_font(19)

    for i, (img, label, conf) in enumerate(items):
        col, row = i % COLS, i // COLS
        x = PAD + col * (CELL + PAD)
        y = PAD + row * (CELL + LABEL_H + PAD)

        # ImageOps.fit centre-crops to a square, which is roughly what
        # CenterCrop showed the model -- so you see what it saw.
        sheet.paste(ImageOps.fit(img, (CELL, CELL)), (x, y))

        # green when the model is sure, amber when hesitant, red when guessing
        colour = (110, 220, 130) if conf >= 0.90 else \
                 (240, 200, 90) if conf >= 0.70 else (240, 120, 120)

        text = f"{label}  {conf:.0%}"
        box = draw.textbbox((0, 0), text, font=font)
        tx = x + (CELL - (box[2] - box[0])) // 2
        draw.text((tx, y + CELL + 7), text, font=font, fill=colour)

    return sheet


def main():
    targets = [Path(a) for a in sys.argv[1:]] or [IMAGES_DIR]

    if not CHECKPOINT.exists():
        print(f"no checkpoint at {CHECKPOINT.name} -- run model.py first")
        return

    # Each argument may be a folder OR a single image, so you can inspect
    # specific photos:  python predict.py cat-dog/test/cat_113.jpg
    files = []
    for t in targets:
        if t.is_dir():
            files += [f for f in sorted(t.iterdir())
                      if f.suffix.lower() in IMAGE_TYPES]
        elif t.is_file():
            files.append(t)
        elif t == IMAGES_DIR:
            # Only auto-create the DEFAULT folder. Doing it for any path turns
            # a typo into an empty directory instead of a clear error.
            t.mkdir(parents=True)
            print(f"created {t}\nPut some images in it and run again.")
            return
        else:
            print(f"does not exist: {t}")
            return

    if not files:
        print("no images found")
        return

    model, classes = load_model()

    # Few enough to fit? Show them all, in the order given. Otherwise sample at
    # random, so repeat runs explore a big folder instead of always showing the
    # same 10. (Add random.seed(0) above if you want the same sample back.)
    shown = files if len(files) <= MAX_IMAGES else random.sample(files, MAX_IMAGES)
    print(f"\n{len(files)} image(s), showing {len(shown)}\n")

    items = []
    for path in shown:
        try:
            img = Image.open(path).convert("RGB")   # PNGs may have 4 channels
            results = predict(model, classes, img)
        except Exception as e:
            print(f"{path.name:<28} skipped ({e})")
            continue

        name, conf = results[0]
        runners = "   ".join(f"{n} {c:.0%}" for n, c in results[1:])
        print(f"{path.name:<28} {name:<10} {conf:>6.1%}      (then {runners})")
        items.append((img, name, conf))

    if not items:
        return

    sheet = build_sheet(items)
    sheet.save(OUTPUT)
    print(f"\nsaved {OUTPUT.name}")
    sheet.show()        # opens in the default image viewer


if __name__ == "__main__":
    main()
