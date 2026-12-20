"""Evaluation metrics: embeddings (GPU) and the results tables with paired statistics (CPU).

  python scripts/eval_metrics.py embed   # DINOv2 + CLIP per image -> fields in experiments/generations.jsonl
  python scripts/eval_metrics.py tables  # tables/*.csv + *.tex, eval/results/metrics.json

Definitions (eval/PROTOCOL.md):
  checklist      VLM yes/no on crank, wheel, keybox, strings, body (0-5); scripts/score_mechanism.py
  posture        VLM yes/no, prompts marked posture: true
  dino_holdout   DINOv2-base CLS cosine to the held-out instrument (Met 1983.487.1), mean over its 2 photos;
                 generated and reference images converted to greyscale first
  dino_train_max highest DINOv2 cosine to any of the 22 training photos (greyscale), a memorisation signal
  studio_rate    share of new-scene images the VLM calls a plain empty studio backdrop
  bleed          share of other-instrument images with a VLM "yes" for crank or keybox
  clip           CLIPScore = 100 * max(cos(image, text), 0), openai/clip-vit-large-patch14; the text is the
                 prompt with the trigger word "mzgurdy " removed (CLIP has never seen it)
Statistics: mean, sd, 95 % bootstrap CI (10,000 resamples, seed 0); LoRA vs no LoRA paired on prompt x seed,
Wilcoxon signed-rank (two-sided, zero differences dropped), effect size = matched-pairs rank-biserial r.
"""
import csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explog import GEN_LOG, ROOT

CLIP_ID = "openai/clip-vit-large-patch14"
CLIP_REV = "32bd64288804d66eefd0ccbe215aa642df71cc41"
TRIGGER = "mzgurdy "


def load():
    return [json.loads(l) for l in open(GEN_LOG)]


def save(recs):
    tmp = str(GEN_LOG) + ".tmp"
    with open(tmp, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, GEN_LOG)


def eval_records(recs):
    """eval_fast records plus the baseline gate images that serve as plain-word strength 0 (seeds 0, 1)."""
    plain = {"a photo of a hurdy-gurdy": "plain_photo", "a musician playing a hurdy-gurdy": "plain_musician",
             "a hurdy-gurdy on a wooden table": "plain_table", "close-up of a hurdy-gurdy keybox": "plain_keybox"}
    out = [r for r in recs if r.get("experiment") == "eval_fast"]
    for r in recs:
        if r.get("experiment") == "baseline_gate" and r["seed"] in (0, 1) and r["prompt"] in plain:
            out.append(dict(r, prompt_set="plain_word", prompt_id=plain[r["prompt"]],
                            posture_prompt=r["prompt_id"] == "musician", checkpoint_step=None))
    return out


# ---------------------------------------------------------------------------------------------
def embed():
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from dino import Dino
    recs = load()
    todo = [r for r in recs if (r.get("experiment") == "eval_fast" or r.get("experiment") == "baseline_gate")
            and "dino_holdout" not in r]
    grey = lambda p: Image.open(os.path.join(ROOT, p)).convert("L").convert("RGB")
    hold = sorted(glob.glob(os.path.join(ROOT, "data/processed/holdout/*.jpg")))
    train = sorted(glob.glob(os.path.join(ROOT, "data/processed/train/*.jpg")))
    d = Dino()
    eh = d.embed([grey(p) for p in hold]); et = torch.cat([d.embed([grey(p)]) for p in train])
    for r in todo:
        e = d.embed([grey(r["file"])])
        r["dino_holdout"] = round(float((e @ eh.T).mean()), 4)
        r["dino_train_max"] = round(float((e @ et.T).max()), 4)
    d.unload()
    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV, torch_dtype=torch.float16).to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV)
    with torch.no_grad():
        for r in todo:
            text = r["prompt"].replace(TRIGGER, "")
            x = proc(text=[text], images=Image.open(os.path.join(ROOT, r["file"])).convert("RGB"),
                     return_tensors="pt", padding=True, truncation=True).to("cuda")
            out = model(**{k: (v.half() if v.dtype == torch.float32 else v) for k, v in x.items()})
            ie = torch.nn.functional.normalize(out.image_embeds.float(), dim=-1)
            te = torch.nn.functional.normalize(out.text_embeds.float(), dim=-1)
            r["clip_score"] = round(100 * max(float((ie * te).sum()), 0.0), 3)
            r["clip_text"] = text
    del model; torch.cuda.empty_cache()
    save(recs)
    print(f"embedded {len(todo)} images")


# ---------------------------------------------------------------------------------------------
def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b):
    """Wilcoxon signed-rank on b - a (LoRA minus base) and matched-pairs rank-biserial r."""
    from scipy.stats import rankdata, wilcoxon
    d = np.asarray(b, float) - np.asarray(a, float)
    nz = d[d != 0]
    if len(nz) == 0:
        return dict(n_pairs=len(d), n_nonzero=0, p=1.0, r_rb=0.0, mean_diff=0.0)
    ranks = rankdata(np.abs(nz))
    r_rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else float("nan")
    return dict(n_pairs=len(d), n_nonzero=len(nz), p=p, r_rb=float(r_rb), mean_diff=float(d.mean()))


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tables():
    E = eval_records(load())
    cond = lambda r: (r.get("checkpoint_step") or 0, float(r.get("lora_strength") or 0.0))
    conds = sorted({cond(r) for r in E if r["prompt_set"] != "plain_word"})
    trig = ("studio", "new_scenes")
    rows, stats = [], []
    key = lambda r: (r["prompt_id"], r["seed"])
    base = {key(r): r for r in E if cond(r) == (0, 0.0)}
    for c in conds:
        R = [r for r in E if cond(r) == c and r["prompt_set"] != "plain_word"]
        T = [r for r in R if r["prompt_set"] in trig]
        P = [r for r in R if r.get("posture_prompt")]
        S = [r for r in R if r["prompt_set"] == "new_scenes"]
        O = [r for r in R if r["prompt_set"] == "other_instruments"]
        def stat(name, vals):
            vals = [v for v in vals if v is not None]
            lo, hi = boot_ci(vals)
            return {f"{name}_mean": float(np.mean(vals)) if vals else None,
                    f"{name}_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    f"{name}_ci_lo": lo, f"{name}_ci_hi": hi, f"{name}_n": len(vals)}
        row = dict(checkpoint=c[0] or "none", strength=c[1])
        row.update(stat("checklist", [r.get("checklist_score") for r in T]))
        row.update(stat("posture", [100.0 * r["posture"] for r in P if "posture" in r]))
        row.update(stat("dino_holdout", [r.get("dino_holdout") for r in T]))
        row.update(stat("dino_train_max", [r.get("dino_train_max") for r in T]))
        row.update(stat("studio_rate", [100.0 * r["studio_backdrop"] for r in S if "studio_backdrop" in r]))
        row.update(stat("bleed", [100.0 * (r["checklist"]["crank"] or r["checklist"]["keybox"]) for r in O if "checklist" in r]))
        row.update(stat("clip", [r.get("clip_score") for r in R]))
        row["core_mechanism_pct"] = 100.0 * np.mean([r["checklist"]["crank"] and r["checklist"]["wheel"] and r["checklist"]["keybox"]
                                                     for r in T if "checklist" in r]) if T else None
        rows.append(row)
        if c != (0, 0.0):
            for m, sel, f in [("checklist", T, lambda r: r.get("checklist_score")),
                              ("dino_holdout", T, lambda r: r.get("dino_holdout")),
                              ("clip", R, lambda r: r.get("clip_score"))]:
                pairs = [(f(base[key(r)]), f(r)) for r in sel if key(r) in base and f(r) is not None and f(base[key(r)]) is not None]
                if pairs:
                    s = paired([a for a, _ in pairs], [b for _, b in pairs])
                    stats.append(dict(checkpoint=c[0], strength=c[1], metric=m, **s))
    # plain word: gate images (strength 0) vs LoRA at 1.0
    plain = []
    PW = [r for r in E if r["prompt_set"] == "plain_word"]
    pbase = {key(r): r for r in PW if cond(r)[1] == 0.0}
    for c in sorted({cond(r) for r in PW}):
        R = [r for r in PW if cond(r) == c]
        v = [r.get("checklist_score") for r in R]
        row = dict(checkpoint=c[0] or "none", strength=c[1], n=len(R), checklist_mean=float(np.mean(v)),
                   checklist_sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                   core_mechanism_pct=100.0 * np.mean([r["checklist"]["crank"] and r["checklist"]["wheel"] and r["checklist"]["keybox"] for r in R]))
        if c[1] > 0:
            pairs = [(pbase[key(r)].get("checklist_score"), r.get("checklist_score")) for r in R if key(r) in pbase]
            row.update({f"vs_base_{k}": v for k, v in paired([a for a, _ in pairs], [b for _, b in pairs]).items()})
        plain.append(row)
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    for name, data in [("metrics", rows), ("paired_tests", stats), ("plain_word", plain)]:
        fields = list(dict.fromkeys(k for d in data for k in d))  # rows may differ (plain word: base has no test)
        with open(os.path.join(ROOT, "tables", f"{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(data)
    # LaTeX: compact main table
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"ckpt & strength & checklist (0--5) & posture \% & DINOv2 hold-out & studio bg \% & bleed \% & CLIP \\", r"\midrule"]
    for r in rows:
        ms = lambda m, nd=2: f"{fmt(r[m + '_mean'], nd)} $\\pm$ {fmt(r[m + '_sd'], nd)}" if r[m + "_n"] else "--"
        L.append(f"{r['checkpoint']} & {r['strength']:.1f} & {ms('checklist')} & {fmt(r['posture_mean'], 0)} & "
                 f"{ms('dino_holdout', 3)} & {fmt(r['studio_rate_mean'], 0)} & {fmt(r['bleed_mean'], 0)} & {ms('clip', 1)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(ROOT, "tables", "metrics.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{rrlrrrr}", r"\toprule", r"ckpt & strength & metric & pairs & mean diff & $r_{rb}$ & $p$ \\", r"\midrule"]
    L += [f"{s['checkpoint']} & {s['strength']:.1f} & {s['metric'].replace('_', ' ')} & {s['n_pairs']} & {s['mean_diff']:.3f} & "
          f"{s['r_rb']:.2f} & {s['p']:.2g} \\\\" for s in stats]
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(ROOT, "tables", "paired_tests.tex"), "w").write("\n".join(L) + "\n")
    os.makedirs(os.path.join(ROOT, "eval/results"), exist_ok=True)
    json.dump(dict(metrics=rows, paired_tests=stats, plain_word=plain), open(os.path.join(ROOT, "eval/results/metrics.json"), "w"), indent=1)
    for r in rows:
        print(f"ckpt {r['checkpoint']:>5} x{r['strength']:.1f}  checklist {fmt(r['checklist_mean'])}±{fmt(r['checklist_sd'])} "
              f"core {fmt(r['core_mechanism_pct'], 0)}%  posture {fmt(r['posture_mean'], 0)}%  dinoHO {fmt(r['dino_holdout_mean'], 3)}  "
              f"trainmax {fmt(r['dino_train_max_mean'], 3)}  studio {fmt(r['studio_rate_mean'], 0)}%  bleed {fmt(r['bleed_mean'], 0)}%  clip {fmt(r['clip_mean'], 1)}")
    for s in stats:
        print(f"  {s['checkpoint']} x{s['strength']} {s['metric']:13} diff {s['mean_diff']:+.3f} r_rb {s['r_rb']:+.2f} p {s['p']:.3g} (n={s['n_pairs']})")
    for p in plain:
        print("plain", p)


if __name__ == "__main__":
    {"embed": embed, "tables": tables}[sys.argv[1]]()
