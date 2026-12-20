"""Figures (figures/*.pdf + 300 dpi *.png), README images (assets/*.jpg) and figures/CAPTIONS.md.

Usage: python scripts/make_figures.py                 # build everything
       python scripts/make_figures.py --list-missing  # print input images that are not on disk
Inputs: eval images (eval/results/images, regenerate with scripts/eval_generate.py), baseline gate
images, data/processed/, tables/metrics.csv, output/mzgurdy_r32/loss.csv.
"""
import csv, json, os, sys, tempfile, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont


def savefig(fig, path, **kw):
    """Save without tool metadata (no Software, Creator, Producer or date)."""
    md = {"Software": None} if path.endswith(".png") else {"Creator": None, "Producer": None, "CreationDate": None}
    fig.savefig(path, metadata=md, **kw)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, ASSETS = os.path.join(ROOT, "figures"), os.path.join(ROOT, "assets")
IMG = os.path.join(ROOT, "eval/results/images")
PICK = "mzgurdy_r32_000001250"     # chosen checkpoint (eval/report.md)
PICK_STEP, PICK_X = 1250, 1.0
TEXT, TEXT2, S1, S2 = "#191919", "#666666", "#257de0", "#f47230"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CAPS = []
MISSING = []


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def ev(cond, pid, seed):
    return os.path.join(IMG, cond, f"{pid}_s{seed}.png")


def lora(st=PICK_X):
    return f"{PICK}_x{st:.1f}"


def tile(path, size):
    if not os.path.exists(path):  # recorded for --list-missing; a grey tile stands in
        MISSING.append(os.path.relpath(path, ROOT))
        return Image.new("RGB", (size, size), "#cccccc")
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.LANCZOS)


def grid(cells, cols, size, label_h=44, title=None, pad=8):
    """cells: list of (path, label-lines). Labels sit under each image."""
    rows = (len(cells) + cols - 1) // cols
    th = 40 if title else 0
    g = Image.new("RGB", (cols * size + (cols + 1) * pad, th + rows * (size + label_h + pad) + pad), "white")
    d = ImageDraw.Draw(g)
    if title:
        d.text((pad, 10), title, fill=TEXT, font=font(20, True))
    for i, (p, lab) in enumerate(cells):
        x = pad + (i % cols) * (size + pad); y = th + pad + (i // cols) * (size + label_h + pad)
        g.paste(tile(p, size) if isinstance(p, str) else p, (x, y))
        for j, line in enumerate(lab):
            d.text((x + 2, y + size + 4 + j * 18), line, fill=TEXT if j == 0 else TEXT2, font=font(15, j == 0))
    return g


def save_img(g, name, asset=None, caption=None):
    g.save(os.path.join(FIG, f"{name}.png"), dpi=(300, 300))
    fig = plt.figure(figsize=(g.width / 300, g.height / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(g, interpolation="none"); ax.axis("off")
    savefig(fig, os.path.join(FIG, f"{name}.pdf")); plt.close(fig)
    if asset:
        a = g.copy()
        if a.width > 1600:
            a = a.resize((1600, round(a.height * 1600 / a.width)), Image.LANCZOS)
        q = 85
        while True:
            a.save(os.path.join(ASSETS, asset), quality=q, optimize=True)
            if os.path.getsize(os.path.join(ASSETS, asset)) < 500_000 or q <= 50:
                break
            q -= 5
    if caption:
        CAPS.append((name, asset, caption))


def fig01_pipeline():
    steps = [("Baseline", "4 prompts x 8 seeds\ncrank+wheel+keybox 0/32"),
             ("CC0 sources", "Cleveland + Met APIs\n32 photos, 7 instruments"),
             ("Clean, balance,\nhold out", "22 train, 2 held out\n(Met 1983.487.1)"),
             ("Captions", "Qwen3-VL-4B\n\"mzgurdy hurdy-gurdy, ...\""),
             ("Training", "ai-toolkit, rank 32\n1500 steps, 26 min"),
             ("Evaluation", "paired seeds, VLM checklist,\nDINOv2, CLIP")]
    fig, ax = plt.subplots(figsize=(12, 2.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 2.2); ax.axis("off")
    for i, (h, b) in enumerate(steps):
        x = 0.1 + i * 2
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.75, 1.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=TEXT2, lw=1))
        ax.text(x + 0.875, 1.45, h, ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT)
        ax.text(x + 0.875, 0.8, b, ha="center", va="center", fontsize=7.5, color=TEXT2)
        if i < len(steps) - 1:
            ax.annotate("", (x + 2.02, 1.1), (x + 1.88, 1.1), arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1))
    savefig(fig, os.path.join(FIG, "fig01_pipeline.png"), dpi=300, bbox_inches="tight")
    savefig(fig, os.path.join(FIG, "fig01_pipeline.pdf"), bbox_inches="tight"); plt.close(fig)
    CAPS.append(("fig01_pipeline", None, "Pipeline: baseline, CC0 museum sources, cleaning, balancing and hold-out, captions, training, evaluation."))


def fig02_baseline():
    G = os.path.join(ROOT, "eval/baseline/gate")
    cells = [(f"{G}/photo_s0.png", ["no crank, no wheel", "\"a photo of a hurdy-gurdy\", seed 0"]),
             (f"{G}/table_s1.png", ["guitar body, no keybox", "\"a hurdy-gurdy on a wooden table\", seed 1"]),
             (f"{G}/keybox_s1.png", ["no keys along the neck", "\"close-up of a hurdy-gurdy keybox\", seed 1"]),
             (f"{G}/musician_s0.png", ["played like a zither", "\"a musician playing a hurdy-gurdy\", seed 0"])]
    g = grid(cells, 4, 380, title="FLUX 3 Image Klein Base, no LoRA (50 steps, CFG 3.5)")
    save_img(g, "fig02_baseline", "baseline.jpg",
             "Base model, strength 0, the baseline gate prompts verbatim. Across all 32 gate images the VLM found crank, wheel and keybox together in 0 and the correct playing posture in 0 of 8.")


def fig03_sources():
    picks = [("data/processed/train/cma_2020-422_00.jpg", "CMA 2020.422", "train, 8"),
             ("data/processed/train/cma_1918-378_04.jpg", "CMA 1918.378", "train, 6"),
             ("data/processed/train/cma_1918-354_05.jpg", "CMA 1918.354", "train, 6"),
             ("data/processed/train/met_89-4-1059_00.jpg", "Met 89.4.1059", "train, 2"),
             ("data/processed/holdout/met_1983-487-1_00.jpg", "Met 1983.487.1", "HELD OUT, 2"),
             ("data/raw/met_89-4-1058_00.jpg", "Met 89.4.1058", "dropped, 431 px"),
             ("data/raw/met_89-4-1055_00.jpg", "Met 89.4.1055", "dropped, 476 px")]
    cells = [(os.path.join(ROOT, p), [a, b]) for p, a, b in picks]
    g = grid(cells, 7, 250, title="Sources: CC0 photos via the Cleveland Museum of Art and The Met open-access APIs")
    save_img(g, "fig03_sources", "sources.jpg",
             "One photo per instrument with museum and accession number. Met 1983.487.1 is the held-out test instrument; two Met photos were too small.")


def fig04_dataset():
    ex = ["cma_2020-422_00", "cma_2020-422_09", "cma_1918-378_01", "cma_1918-378_02",
          "cma_1918-354_03", "cma_1918-354_00", "cma_2020-422_08", "met_89-4-1059_01"]
    cells = []
    for s in ex:
        cap = open(os.path.join(ROOT, f"data/processed/train/{s}.txt")).read().strip().replace("mzgurdy hurdy-gurdy, ", "")
        lines = textwrap.wrap(cap, 40)[:4]
        cells.append((os.path.join(ROOT, f"data/processed/train/{s}.jpg"), [s] + lines))
    g = grid(cells, 4, 360, label_h=96, title="Training images and captions (every caption starts with \"mzgurdy hurdy-gurdy, \")")
    save_img(g, "fig04_dataset", "dataset.jpg", "8 of the 22 training images with their captions (prefix omitted).")


def fig05_before_after():
    rows = [("studio_threequarter", 101, "studio three-quarter"), ("scene_tavern", 101, "medieval tavern"),
            ("scene_stage", 101, "concert stage")]
    cells = []
    for pid, sd, lab in rows:
        cells += [(ev("base", pid, sd), [f"no LoRA", f"{lab}, seed {sd}"]),
                  (ev(lora(), pid, sd), [f"LoRA {PICK_X:.1f}, step {PICK_STEP}", f"{lab}, seed {sd}"])]
    g = grid(cells, 6, 300, title="Same prompt, same seed: without and with the LoRA")
    save_img(g, "fig05_before_after", "before_after.jpg",
             f"Paired images, checkpoint {PICK_STEP}, strength 0 vs {PICK_X}. Prompts in eval/prompts.yaml (studio_threequarter, scene_tavern, scene_stage).")


def fig06_strength():
    pid, sd = "scene_painting", 101
    cells = [(ev("base", pid, sd), ["strength 0", f"seed {sd}"]),
             (ev(lora(0.8), pid, sd), ["strength 0.8", f"step {PICK_STEP}"]),
             (ev(lora(1.0), pid, sd), ["strength 1.0", f"step {PICK_STEP}"])]
    g = grid(cells, 3, 420, title="\"an oil painting of a mzgurdy hurdy-gurdy resting on a chair by a window\"")
    save_img(g, "fig06_strength", "strength.jpg",
             f"LoRA strength 0 / 0.8 / 1.0, checkpoint {PICK_STEP}, seed {sd}. The fast track has no 0.6 (eval/PROTOCOL.md).")


def fig07_hero():
    picks = [("scene_stage", 101), ("scene_alley", 101), ("scene_tavern", 101),
             ("scene_painting", 101), ("scene_street", 101), ("scene_stage", 100)]
    names = {"scene_stage": "concert stage", "scene_alley": "neon alley, rain", "scene_tavern": "medieval tavern",
             "scene_painting": "oil painting", "scene_street": "street musician"}
    cells = [(ev(lora(), p, s), [names[p], f"seed {s}, strength {PICK_X:.1f}, step {PICK_STEP}"]) for p, s in picks]
    g = grid(cells, 3, 512)
    save_img(g, "fig07_hero", "hero.jpg", f"New scenes, none in the training data. Checkpoint {PICK_STEP}, strength {PICK_X}, prompts in eval/prompts.yaml.")


def fig08_failures():
    cells = [(ev("mzgurdy_r32_000001500_x1.0", "scene_alley", 101), ["held upright like a lute", "neon alley, step 1500, x1.0, seed 101"]),
             (ev(lora(), "scene_street", 101), ["no crank turned", "street, step 1250, x1.0, seed 101"]),
             (ev("mzgurdy_r32_000001500_x1.0", "studio_threequarter", 100), ["copies the 2020.422 cord", "studio, step 1500, x1.0, seed 100"]),
             (os.path.join(ROOT, "data/processed/train/cma_2020-422_02.jpg"), ["training photo 2020.422_02", "for comparison"])]
    g = grid(cells, 4, 380, title="Failures")
    save_img(g, "fig08_failures", "failures.jpg",
             "Failure cases: in the neon alley at step 1500 the instrument is held upright like a lute and the keybox is only partly drawn; at step 1250 the street player holds it on the lap and only presses the keys (other players do turn the crank, eval/report.md); a coiled cord copied from training instrument CMA 2020.422 appears in 4 of 6 studio images at step 1250, strength 1.0, and at step 1500.")


def fig09_metrics():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "tables/metrics.csv"))))
    def series(st):
        pts = [(0, rows[0])] + [(int(r["checkpoint"]), r) for r in rows if r["checkpoint"] != "none" and float(r["strength"]) == st]
        return sorted(pts, key=lambda p: p[0])
    panels = [("checklist_mean", "mechanism checklist (0-5)"), ("dino_holdout_mean", "DINOv2 sim. to held-out instrument"),
              ("clip_mean", "CLIP score")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, (m, lab) in zip(axes, panels):
        for st, col in ((0.8, S2), (1.0, S1)):
            pts = series(st)
            ax.plot([p for p, _ in pts], [float(r[m]) for _, r in pts], color=col, lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"strength {st}")
        ax.set_title(lab, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("training step (0 = no LoRA)", fontsize=8, color=TEXT2)
        ax.set_xticks([0, 1250, 1500]); ax.tick_params(labelsize=8, colors=TEXT2)
        ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, os.path.join(FIG, "fig09_metrics.png"), dpi=300); savefig(fig, os.path.join(FIG, "fig09_metrics.pdf"))
    savefig(fig, os.path.join(ASSETS, "metrics.png"), dpi=150); plt.close(fig)
    CAPS.append(("fig09_metrics", "metrics.png", "Metric means against training step, n = 16 trigger images per point (CLIP: 20). Step 0 is the shared no-LoRA baseline. Only the last two checkpoints were evaluated (fast track)."))


FIGS = ("fig01_pipeline", "fig02_baseline", "fig03_sources", "fig04_dataset", "fig05_before_after",
        "fig06_strength", "fig07_hero", "fig08_failures", "fig09_metrics")


def missing_inputs():
    """Dry run into a temporary folder; returns the input images that are not on disk."""
    global FIG, ASSETS
    keep = FIG, ASSETS
    with tempfile.TemporaryDirectory() as tmp:
        FIG = ASSETS = tmp
        for name in FIGS:
            globals()[name]()
    FIG, ASSETS = keep
    CAPS.clear()
    return sorted(set(MISSING))


def main():
    missing = missing_inputs()
    if "--list-missing" in sys.argv:
        print("\n".join(missing)); return
    if missing:
        sys.exit("missing inputs (scripts/regen_images.py rebuilds them):\n  " + "\n  ".join(missing))
    os.makedirs(FIG, exist_ok=True); os.makedirs(ASSETS, exist_ok=True)
    for name in FIGS:
        globals()[name](); print("ok", name)
    L = ["# Figure captions", "", "Every panel: FLUX 3 Image Klein Base, FP8, 1024², 50 steps, CFG 3.5, empty negative prompt. "
         "Prompt, seed and settings for every image are in `experiments/generations.jsonl`.", ""]
    L += [f"- `{n}`" + (f" (README: `assets/{a}`)" if a else "") + f": {c}" for n, a, c in CAPS]
    L += ["- `train_loss_mzgurdy_r32`: training loss per step and its EMA (span 50), `output/mzgurdy_r32/loss.csv`."]
    open(os.path.join(FIG, "CAPTIONS.md"), "w").write("\n".join(L) + "\n")
    for a in sorted(os.listdir(ASSETS)):
        print(a, os.path.getsize(os.path.join(ASSETS, a)) // 1024, "KB", Image.open(os.path.join(ASSETS, a)).size)


if __name__ == "__main__":
    main()
