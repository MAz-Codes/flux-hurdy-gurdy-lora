"""Hurdy-gurdy mechanism checklist (0-5) + playing-posture check, scored by the local VLM.

Usage: python scripts/score_mechanism.py <experiment>   (e.g. baseline_gate)
Reads every record of that experiment from experiments/generations.jsonl, scores the image,
and writes the scores back into the same record (fields: checklist, checklist_score,
posture, scorer). Agreement with a blind hand check: tables/judge_validation.csv.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explog import GEN_LOG, ROOT
from vlm import VLM

CHECKLIST = {
    "crank": "Look at this image. Is there a hurdy-gurdy hand crank: a bent metal rod with a handle, "
             "sticking out of the tail end (the wide end) of the instrument's body?",
    "wheel": "Look at this image. Is there a round wooden wheel set into the top of the instrument's body near "
             "its wide end, mostly hidden under a small arched cover, with the strings passing over it?",
    "keybox": "Look at this image. Is there a long narrow box running along the neck of the instrument, "
              "with a row of small wooden keys sticking out of its side?",
    "strings": "Look at this image. Are there strings stretched lengthwise along the top of the instrument's body?",
    "body": "Look at this image. Is the instrument's body shaped like a pear or a lute: rounded and deep at one end, "
            "narrowing towards the neck?",
}
POSTURE = ("Look at this image. Is a person playing the instrument by turning a crank at the instrument's end "
           "with one hand while pressing keys along the side of the neck with the other hand?")
BACKDROP = ("Look at this image. Is the object shown alone on a plain, empty studio backdrop, "
            "with no room, street, stage, furniture or other scenery around it?")
SCORER_NOTE = "vlm_unvalidated"


def main(experiment):
    recs = [json.loads(l) for l in open(GEN_LOG)]
    vlm = VLM()
    t0 = time.time()
    for r in recs:
        if r.get("experiment") != experiment or "checklist" in r:
            continue
        img = os.path.join(ROOT, r["file"])
        cl = {}
        for k, q in CHECKLIST.items():
            cl[k], _ = vlm.yes_no(img, q)
        r["checklist"] = cl
        r["checklist_score"] = sum(cl.values())
        if r.get("posture_prompt") or r.get("prompt_id") == "musician":  # eval flag, or the baseline gate prompt
            r["posture"], _ = vlm.yes_no(img, POSTURE)
        if r.get("prompt_set") == "new_scenes":
            r["studio_backdrop"], _ = vlm.yes_no(img, BACKDROP)
        r["scorer"] = f"{vlm.model_id}, greedy, {SCORER_NOTE}"
        print(r["file"], r["checklist_score"], cl, "posture:", r.get("posture"),
              "backdrop:", r.get("studio_backdrop"), flush=True)
    vlm.unload()
    tmp = str(GEN_LOG) + ".tmp"
    with open(tmp, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, GEN_LOG)
    print(f"scored in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
