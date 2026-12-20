"""Caption QA (data/caption_qa.md) and data/manifest.csv for the museum dataset.

Joins data/raw/sources.csv (API metadata, licence field as returned),
data/processed/prep_log.csv (crop/drop decisions) and the .txt captions.
"""
import csv, json, os, re, statistics, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caption import BACKDROPS, BANNED, TRIGGER, mechanism_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    src = {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data/raw/sources.csv")))}
    prep = list(csv.DictReader(open(os.path.join(ROOT, "data/processed/prep_log.csv"))))
    caprec = {json.loads(l)["file"]: json.loads(l)
              for l in open(os.path.join(ROOT, "data/processed/captions.jsonl"))}
    rows = []
    for p in prep:
        s = src[p["source_file"]]
        cap = ""
        if p["out_file"]:
            cap = open(os.path.join(ROOT, os.path.splitext(p["out_file"])[0] + ".txt")).read().strip()
        rows.append(dict(
            file=p["out_file"], split=p["status"] if p["status"] in ("train", "holdout") else "",
            status=p["status"], reason=p["reason"], museum=s["museum"], object_id=s["object_id"],
            accession_number=s["accession_number"], title=s["title"], date=s["date"],
            culture=s["culture"], image_url=s["image_url"], object_url=s["object_url"],
            licence_field=s["licence_field"], licence_value=s["licence_value"],
            download_date=s["download_date"], source_file=p["source_file"],
            source_sha256=s["sha256"], sha256=p["sha256"], width=p["width"], height=p["height"],
            crop_box=p["crop_box"], bucket=p["bucket"], caption=cap))
    with open(os.path.join(ROOT, "data/manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ---- caption QA ----
    kept = [r for r in rows if r["file"]]
    caps = [r["caption"] for r in kept]
    words = [len(c.split()) for c in caps]
    med = statistics.median(words)
    lo, hi = 0.5 * med, 1.5 * med  # length outlier: under half or over 1.5x the median word count
    dup = {c: n for c, n in Counter(caps).items() if n > 1}
    issues = []
    for r, n in zip(kept, words):
        c, f = r["caption"], os.path.basename(r["file"])
        if not c: issues.append((f, "empty caption"))
        if not c.startswith(TRIGGER + ","): issues.append((f, f"does not start with '{TRIGGER},'"))
        if c.count(TRIGGER) != 1: issues.append((f, f"'{TRIGGER}' appears {c.count(TRIGGER)} times"))
        if sum(b in c for b in BACKDROPS) != 1: issues.append((f, "missing or multiple backdrop phrases"))
        m = mechanism_words(c)
        if m: issues.append((f, f"mechanism/instrument word(s): {sorted(set(m))}"))
        if not lo <= n <= hi: issues.append((f, f"length outlier: {n} words (median {med})"))
        if c in dup: issues.append((f, "duplicate caption"))
        for fl in caprec.get(r["file"], {}).get("flags", []):
            issues.append((f, "captioner: " + fl))
    L = ["# Caption QA (hurdy-gurdy dataset)", "",
         f"Captioner: {next(iter(caprec.values()))['captioner']}", "",
         f"- Captions checked: {len(caps)} ({sum(r['split']=='train' for r in kept)} train, "
         f"{sum(r['split']=='holdout' for r in kept)} hold-out)",
         f"- Empty: {sum(not c for c in caps)}",
         f"- Exact duplicates: {sum(dup.values())}",
         f"- Missing '{TRIGGER}' prefix: {sum(not c.startswith(TRIGGER + ',') for c in caps)}",
         f"- Missing backdrop phrase: {sum(sum(b in c for b in BACKDROPS) != 1 for c in caps)}",
         "- Backdrop phrases (measured): " + ", ".join(f"'{b}' {sum(b in c for c in caps)}" for b in BACKDROPS),
         f"- Mechanism or instrument words (regex `{BANNED}`): "
         f"{sum(bool(mechanism_words(c)) for c in caps)} (hand-set close-up view phrases exempt)",
         f"- Length (words): min {min(words)}, median {med}, max {max(words)}; "
         f"outliers (outside {lo:g}-{hi:g} words, i.e. 0.5-1.5x median): {sum(not lo <= x <= hi for x in words)}",
         "", "## Issues", ""]
    L += [f"- `{f}`: {msg}" for f, msg in issues] or ["None."]
    L += ["", "## All captions", "", "| file | split | words | caption |", "|---|---|---|---|"]
    L += [f"| {os.path.basename(r['file'])} | {r['split']} | {n} | {r['caption']} |" for r, n in zip(kept, words)]
    open(os.path.join(ROOT, "data/caption_qa.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:14]))
    print(f"issues: {len(issues)}")


if __name__ == "__main__":
    main()
