"""Preprocessing: data/raw/ (museum downloads) -> data/processed/{train,holdout}/.

Order of steps:
  1. resolution check on the raw download (short side < 1024 px -> drop)
  2. label/mount check: crop out painted accession numbers, or drop the image
     if the number sits on the instrument itself (cannot be cropped cleanly)
  3. hold out one whole Met instrument as the test set
  4. balance: at most 8 images per instrument (hand-picked views, see BALANCE)
  5. EXIF transpose, strip all metadata (re-encode from pixels only)
  6. perceptual-hash near-duplicate check (pHash, Hamming distance <= 6)
  7. centre-crop to the nearest aspect-ratio bucket, resize to short side 1024
Every decision is written to data/processed/prep_log.csv.
"""
import csv, hashlib, os
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data/raw")
OUT = os.path.join(ROOT, "data/processed")
MIN_SHORT = 1024
MAX_PER_INSTRUMENT = 8
PHASH_DUP = 6

# Painted red accession numbers (museum marks, not part of the design).
# Crop box as fractions (x0, y0, x1, y1) of the original image.
CROPS = {
    "cma_1918-354_03": (0.25, 0.0, 1.0, 1.0),  # "18.354" at x 10-20 %, y 70-78 %
    "cma_1918-378_03": (0.28, 0.0, 1.0, 1.0),  # "18.378" at x 16-25 %, y 67-75 %
}
DROP_LABEL = {
    "cma_1918-354_06": "painted accession number '18.354' on the tail-end body, centre of the object",
    "cma_1918-378_06": "painted accession number '18.378' on the tail-end body next to the crank",
}
HOLDOUT = "1983.487.1"  # Met, Gilbert Nigout, ca. 1879, 2 photos (both black-and-white)
# 2020.422 has 12 views; keep 8. Dropped one of each near-identical view pair:
# 01 (lid-closed twin of 02), 04 (twin of 03, mirrored oblique), 06 (twin of 00, side),
# 10 (lid-open twin of 09, top-down).
BALANCE_DROP = {
    "cma_2020-422_01": "same camera angle as _02 (top oblique from the head); _02 kept because the open keybox lid adds variety",
    "cma_2020-422_04": "mirror of _03 (oblique from above)",
    "cma_2020-422_06": "same side view as _00",
    "cma_2020-422_10": "same top-down view as _09",
}
BUCKETS = [(1, 1), (4, 3), (3, 4), (3, 2), (2, 3), (16, 9), (9, 16), (2, 1), (1, 2)]


def phash(im, size=32, keep=8):
    g = np.asarray(im.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    n = np.arange(size)
    dct = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * size))
    d = (dct @ g @ dct.T)[:keep, :keep]
    return (d > np.median(d.ravel()[1:])).ravel()


def bucket_crop(im):
    W, H = im.size
    ar = W / H
    bw, bh = min(BUCKETS, key=lambda b: abs(np.log(ar) - np.log(b[0] / b[1])))
    t = bw / bh
    if ar > t:  # too wide -> trim sides
        nw = round(H * t); x0 = (W - nw) // 2; box = (x0, 0, x0 + nw, H)
    else:
        nh = round(W / t); y0 = (H - nh) // 2; box = (0, y0, W, y0 + nh)
    im = im.crop(box)
    s = MIN_SHORT / min(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    trimmed = 1 - (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
    return im, f"{bw}:{bh}", trimmed


def main():
    rows = list(csv.DictReader(open(os.path.join(SRC, "sources.csv"))))
    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "holdout"), exist_ok=True)
    log, kept_hashes = [], []
    for r in rows:
        stem = os.path.splitext(os.path.basename(r["file"]))[0]
        rec = dict(source_file=r["file"], accession_number=r["accession_number"],
                   museum=r["museum"], status="", reason="", out_file="", bucket="",
                   crop_box="", width="", height="", sha256="")
        im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, r["file"]))).convert("RGB")
        if min(im.size) < MIN_SHORT:
            rec.update(status="dropped", reason=f"resolution: short side {min(im.size)} px < {MIN_SHORT}")
        elif stem in DROP_LABEL:
            rec.update(status="dropped", reason="label: " + DROP_LABEL[stem])
        elif stem in BALANCE_DROP:
            rec.update(status="dropped", reason="balance: " + BALANCE_DROP[stem])
        if rec["status"]:
            log.append(rec); continue
        if stem in CROPS:
            x0, y0, x1, y1 = CROPS[stem]; W, H = im.size
            im = im.crop((round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H)))
            rec["crop_box"] = f"{x0},{y0},{x1},{y1}"
            rec["reason"] = "label cropped out; "
            if min(im.size) < MIN_SHORT:
                rec.update(status="dropped", reason=rec["reason"] + "short side < 1024 after crop")
                log.append(rec); continue
        h = phash(im)
        dup = [f for f, hh in kept_hashes if int((h != hh).sum()) <= PHASH_DUP]
        if dup:
            rec.update(status="dropped", reason=f"near-duplicate of {dup[0]} (pHash)")
            log.append(rec); continue
        im, bucket, trimmed = bucket_crop(im)
        split = "holdout" if r["accession_number"] == HOLDOUT else "train"
        out = os.path.join(OUT, split, stem + ".jpg")
        # Re-encode from raw pixels: no EXIF, ICC, XMP or comments survive.
        Image.frombytes("RGB", im.size, im.tobytes()).save(out, quality=95, subsampling=0)
        kept_hashes.append((stem, h))
        rec.update(status=split, out_file=os.path.relpath(out, ROOT), bucket=bucket,
                   width=im.width, height=im.height,
                   reason=rec["reason"] + f"bucket {bucket}, {trimmed:.0%} trimmed",
                   sha256=hashlib.sha256(open(out, "rb").read()).hexdigest())
        log.append(rec)
    with open(os.path.join(OUT, "prep_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    for st in ("train", "holdout", "dropped"):
        print(st, sum(l["status"] == st for l in log))
    for l in log:
        print(f"{l['status']:8} {os.path.basename(l['source_file']):24} {l['reason']}")


if __name__ == "__main__":
    main()
