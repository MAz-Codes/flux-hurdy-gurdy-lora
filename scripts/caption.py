"""Captions with the local VLM (Qwen3-VL-4B-Instruct, greedy).

Rules: caption starts with "mzgurdy hurdy-gurdy"; ends with a measured
backdrop phrase; describes view, lighting and decoration, never the
mechanism (crank, wheel, keys/keybox, strings, tangents); "hurdy-gurdy" appears only in the trigger.
Writes <image>.txt next to each image in data/processed/{train,holdout}/ and
data/processed/captions.jsonl (raw VLM answers kept for the QA record).
"""
import glob, json, os, re, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm import VLM, ROOT

TRIGGER = "mzgurdy hurdy-gurdy"
OLD_BG = "plain white studio background"  # earlier wording, before backdrops were measured
BG_GREY = "plain light grey studio background"
BG_FADE = "grey studio background fading to black at the top"
BG_WHITE = "plain white studio background"
BACKDROPS = (BG_FADE, BG_GREY, BG_WHITE)
BANNED = r"\b(crank\w*|wheels?|keys?|keybox\w*|keyboard|strings?|tangents?|hurdy|gurdy|vielle|tuning|pegs?|handle)\b"
NOPARTS = ("Do not mention or name any parts or mechanism: no crank, handle, wheel, keys, keybox, "
           "strings, pegs or tuning. Do not name the instrument.")
# The brief allows naming the region for close-up views ("close-up of the keybox / crank /
# wheel"). The VLM does not know hurdy-gurdy anatomy, so these four views are set by hand
# from the museum photo sequence. Only these exact phrases may contain part names.
VIEW_OVERRIDE = {
    "cma_1918-354_02": "close-up of the keybox from the side",
    "cma_1918-378_02": "close-up of the keybox from the side",
    "cma_1918-354_03": "close-up of the wheel cover at an angle",
    "cma_1918-378_03": "close-up of the wheel cover at an angle",
}
ALLOWED = sorted(set(VIEW_OVERRIDE.values()), key=len, reverse=True)


def mechanism_words(caption):
    for a in ALLOWED:
        caption = caption.replace(a, "")
    return re.findall(BANNED, caption.replace(TRIGGER, ""), re.I)


Q = {
    "view": "In at most 10 words, describe only the camera viewpoint and framing of this photo of an object "
            "(for example: 'side view of the whole object', 'close-up from above', 'three-quarter view from the back'). "
            + NOPARTS + " Answer with the phrase only.",
    "decoration": "Look closely at this photo. In at most 15 words, name the wood colours you can see and "
                  "only the surface decoration that is clearly visible in this particular photo, such as a carved "
                  "head, stripes, inlay or painted patterns. Leave out anything you cannot clearly see. "
                  + NOPARTS + " Answer with the phrase only.",
    "lighting": "In at most 6 words, describe only the lighting of this photo (for example: 'soft even studio "
                "light', 'directional light from the left'). Answer with the phrase only.",
}


def clean(s):
    s = s.strip().strip('."\'').replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    return s[0].lower() + s[1:] if s else s


def is_bw(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((256, 256))).astype(int)
    return float(np.abs(a - a.mean(-1, keepdims=True)).mean()) < 1.0  # grayscale files give exactly 0


def backdrop(path):
    """Backdrop phrase from border brightness, image scaled to 200x200, luminance 0-255.
    Sides = mean of the outer 8 rows (top/bottom) or 6 columns (left/right).
    top < 70 and bottom > 150 -> dark-to-light fade; mean of the 3 brightest sides > 215 -> white
    (the darkest side is skipped because the object often touches one edge); else light grey."""
    a = np.asarray(Image.open(path).convert("L").resize((200, 200))).astype(float)
    top, bottom, left, right = a[:8].mean(), a[-8:].mean(), a[:, :6].mean(), a[:, -6:].mean()
    if top < 70 and bottom > 150:
        return BG_FADE
    if np.mean(sorted([top, bottom, left, right])[1:]) > 215:
        return BG_WHITE
    return BG_GREY


def rebackdrop():
    """Swap only the backdrop phrase in existing captions (keeps the reviewed VLM text)."""
    path = os.path.join(ROOT, "data/processed/captions.jsonl")
    recs = [json.loads(l) for l in open(path)]
    for r in recs:
        f = os.path.join(ROOT, r["file"])
        bg = backdrop(f)
        assert r["caption"].endswith(", " + OLD_BG) or r["caption"].endswith(", " + bg), r["caption"]
        r["caption"] = r["caption"].rsplit(", ", 1)[0] + ", " + bg
        r["backdrop"] = bg
        open(os.path.splitext(f)[0] + ".txt", "w").write(r["caption"] + "\n")
        print(f"{os.path.basename(f):24} {bg}")
    with open(path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data/processed/train/*.jpg"))) + \
            sorted(glob.glob(os.path.join(ROOT, "data/processed/holdout/*.jpg")))
    vlm = VLM()
    out = []
    for f in files:
        parts, raw, flags = {}, {}, []
        stem = os.path.splitext(os.path.basename(f))[0]
        for k, q in Q.items():
            if k == "view" and stem in VIEW_OVERRIDE:
                parts[k] = VIEW_OVERRIDE[stem]; raw[k] = ["(set by hand)"]; continue
            a = clean(vlm.ask(f, q, max_new_tokens=40))
            raw[k] = [a]
            if re.search(BANNED, a, re.I):  # one stricter retry, then strip the offending phrase
                a = clean(vlm.ask(f, q + " Remember: no part names at all.", max_new_tokens=40))
                raw[k].append(a)
                if re.search(BANNED, a, re.I):
                    flags.append(f"{k}: mechanism word after retry, removed")
                    a = ", ".join(p for p in re.split(r",\s*", a) if not re.search(BANNED, p, re.I))
            parts[k] = a
        bw = is_bw(f)
        cap = ", ".join(p for p in [TRIGGER, parts["view"], parts["decoration"],
                                    "black-and-white photograph" if bw else "", parts["lighting"], backdrop(f)] if p)
        open(os.path.splitext(f)[0] + ".txt", "w").write(cap + "\n")
        rec = dict(file=os.path.relpath(f, ROOT), caption=cap, black_and_white=bw, raw=raw, flags=flags,
                   captioner=vlm.model_id + ", greedy")
        out.append(rec)
        print(rec["file"], "|", cap, "|", flags, flush=True)
    vlm.unload()
    with open(os.path.join(ROOT, "data/processed/captions.jsonl"), "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    rebackdrop() if sys.argv[1:] == ["--backdrop-only"] else main()
