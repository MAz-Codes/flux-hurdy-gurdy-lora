"""Baseline report: eval/baseline/scores.csv and eval/baseline/grid.jpg from the scored
baseline_gate records in experiments/generations.jsonl."""
import csv, json, os, statistics, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explog import GEN_LOG, ROOT

ITEMS = ["crank", "wheel", "keybox", "strings", "body"]
ORDER = ["photo", "musician", "table", "keybox"]


def main():
    recs = [json.loads(l) for l in open(GEN_LOG)]
    recs = [r for r in recs if r.get("experiment") == "baseline_gate" and "checklist" in r]
    recs.sort(key=lambda r: (ORDER.index(r["prompt_id"]), r["seed"]))
    out = os.path.join(ROOT, "eval/baseline/scores.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "prompt_id", "prompt", "seed"] + ITEMS + ["checklist_score", "posture", "scorer"])
        for r in recs:
            w.writerow([r["file"], r["prompt_id"], r["prompt"], r["seed"]] +
                       [int(r["checklist"][k]) for k in ITEMS] +
                       [r["checklist_score"], "" if "posture" not in r else int(r["posture"]), r["scorer"]])
    # summary
    print(f"n={len(recs)}")
    for k in ITEMS:
        print(f"{k:8} {sum(r['checklist'][k] for r in recs)}/{len(recs)}")
    sc = [r["checklist_score"] for r in recs]
    print(f"checklist mean {statistics.mean(sc):.2f} sd {statistics.stdev(sc):.2f}")
    for p in ORDER:
        s = [r["checklist_score"] for r in recs if r["prompt_id"] == p]
        print(f"  {p:9} mean {statistics.mean(s):.2f}")
    po = [r["posture"] for r in recs if "posture" in r]
    print(f"posture {sum(po)}/{len(po)}")
    core = sum(r["checklist"]["crank"] and r["checklist"]["wheel"] and r["checklist"]["keybox"] for r in recs)
    print(f"crank+wheel+keybox all yes: {core}/{len(recs)}")
    # grid: 4 rows (prompts) x 8 seeds
    T, PAD = 320, 46
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    seeds = sorted({r["seed"] for r in recs})
    g = Image.new("RGB", (len(seeds) * T, len(ORDER) * (T + PAD + 26)), "white")
    d = ImageDraw.Draw(g)
    for i, p in enumerate(ORDER):
        y0 = i * (T + PAD + 26)
        rp = [r for r in recs if r["prompt_id"] == p]
        d.text((6, y0 + 3), f"\"{rp[0]['prompt']}\"  (FLUX 3 Image Klein Base, no LoRA, 50 steps, CFG 3.5)", fill="black", font=fb)
        for j, r in enumerate(rp):
            im = Image.open(os.path.join(ROOT, r["file"])).convert("RGB").resize((T - 4, T - 4))
            g.paste(im, (j * T + 2, y0 + 26))
            yes = "".join(k[0].upper() if r["checklist"][k] else "·" for k in ITEMS)
            pos = "" if "posture" not in r else ("  posture ✓" if r["posture"] else "  posture ✗")
            d.text((j * T + 6, y0 + 26 + T), f"seed {r['seed']}   {r['checklist_score']}/5 {yes}{pos}", fill="black", font=f)
    d.text((6, g.height - 20), "Checklist letters: C crank, W wheel, K keybox, S strings over body, B pear/lute body (VLM-scored, unvalidated)", fill="black", font=f)
    g.save(os.path.join(ROOT, "eval/baseline/grid.jpg"), quality=88)


if __name__ == "__main__":
    main()
