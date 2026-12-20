"""Blind hand-check set for validating the VLM judge (eval/PROTOCOL.md, Hand validation).

  python scripts/hand_check.py make     # pick 20 images, copy as eval/hand_check/NN.jpg + index.html
  python scripts/hand_check.py compare  # read eval/hand_check/hand_scores.csv, agreement vs the VLM

Picks 10 no-LoRA and 10 LoRA (step 1500, strength 1.0) images with the same mix of prompt sets
(studio 2, new scenes 4, other instruments 2, plain word 2), in a shuffled order. The page shows
no prompt, strength or checkpoint. The mapping is in key.csv (do not open it before scoring).
"""
import csv, json, os, random, sys
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_metrics import eval_records, load
from explog import ROOT

OUT = os.path.join(ROOT, "eval/hand_check")
ITEMS = ["crank", "wheel", "keybox", "strings", "body"]
MIX = {"studio": 2, "new_scenes": 4, "other_instruments": 2, "plain_word": 2}


def make():
    rng = random.Random(0)
    E = eval_records(load())
    pick = []
    for lora in (False, True):
        for sset, n in MIX.items():
            pool = [r for r in E if r["prompt_set"] == sset and
                    ((not lora and not r.get("lora_strength")) or
                     (lora and r.get("checkpoint_step") == 1500 and r.get("lora_strength") == 1.0))]
            if sset == "new_scenes":  # 2 with a player, 2 without
                pos = [r for r in pool if r.get("posture_prompt")]; neg = [r for r in pool if not r.get("posture_prompt")]
                pick += rng.sample(pos, 2) + rng.sample(neg, 2)
            else:
                pick += rng.sample(pool, n)
    rng.shuffle(pick)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "key.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["id", "file", "prompt_set", "prompt_id", "seed", "checkpoint_step", "lora_strength"])
        for i, r in enumerate(pick, 1):
            im = Image.open(os.path.join(ROOT, r["file"])).convert("RGB"); im.thumbnail((900, 900))
            im.save(os.path.join(OUT, f"{i:02d}.jpg"), quality=90)
            w.writerow([f"{i:02d}", r["file"], r["prompt_set"], r["prompt_id"], r["seed"], r.get("checkpoint_step"), r.get("lora_strength")])
    q = {"crank": "Hand crank: a bent rod with a handle sticking out of the wide (tail) end of the body",
         "wheel": "Wooden wheel in the top of the body near the wide end, mostly under a small arched cover, strings over it",
         "keybox": "Long narrow box along the neck with a row of small wooden keys sticking out of its side",
         "strings": "Strings stretched lengthwise along the top of the body",
         "body": "Body shaped like a pear or lute: rounded and deep at one end, narrowing towards the neck",
         "posture": "Only if a person plays it: one hand turns a crank at the end, the other presses keys along the neck"}
    cards = []
    for i in range(1, len(pick) + 1):
        rows = "".join(f'<tr><td>{k}</td><td><label><input type="radio" name="{i:02d}_{k}" value="1">yes</label> '
                       f'<label><input type="radio" name="{i:02d}_{k}" value="0">no</label>'
                       + (f' <label><input type="radio" name="{i:02d}_{k}" value="" checked>n/a</label>' if k == "posture" else "")
                       + "</td></tr>" for k in ITEMS + ["posture"])
        cards.append(f'<section><h2>{i:02d}</h2><img src="{i:02d}.jpg"><table>{rows}</table></section>')
    legend = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in q.items())
    html = f"""<!doctype html><meta charset="utf-8"><title>Hand check: hurdy-gurdy mechanism</title>
<style>body{{font:15px system-ui;max-width:1000px;margin:2em auto;padding:0 1em}}section{{border-top:1px solid #ccc;padding:1em 0}}
img{{max-width:100%;max-height:70vh;display:block}}td{{padding:.2em 1em .2em 0}}button{{font-size:16px;padding:.5em 1em}}</style>
<h1>Hand check: 20 images</h1><p>Score what you see, not what the prompt might have been. Answer every item for
every image, even if there is no hurdy-gurdy (then most answers are no). Posture: answer only if a person is playing; otherwise leave n/a.
When done, press the button at the bottom; it downloads <code>hand_scores.csv</code>. Put that file in <code>eval/hand_check/</code>.</p>
<p>The five parts on a real instrument (a training photo, not one of the 20). In generated images they may be distorted, partly hidden or missing. The wheel itself is usually hidden: answer yes for the wheel if you see the arched cover over it. Posture: yes only if one hand is on a crank and the other on the keys.</p><img src="parts_guide.jpg" alt="Labelled hurdy-gurdy parts" style="max-height:none"><ul>{legend}</ul>{''.join(cards)}
<p><button onclick="dl()">Download hand_scores.csv</button> <span id="msg"></span></p>
<script>
function dl(){{const items={json.dumps(ITEMS + ["posture"])};let out="id,"+items.join(",")+"\\n",miss=0;
for(let i=1;i<={len(pick)};i++){{const id=String(i).padStart(2,"0");const v=items.map(k=>{{const e=document.querySelector(`input[name="${{id}}_${{k}}"]:checked`);if(!e&&k!=="posture")miss++;return e?e.value:""}});out+=id+","+v.join(",")+"\\n"}}
if(miss){{document.getElementById("msg").textContent=miss+" answers missing";return}}
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out],{{type:"text/csv"}}));a.download="hand_scores.csv";a.click()}}
</script>"""
    open(os.path.join(OUT, "index.html"), "w").write(html)
    print(f"{len(pick)} images -> {OUT}/index.html")


def kappa(a, b):
    a, b = [int(x) for x in a], [int(x) for x in b]
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def compare():
    key = {r["id"]: r for r in csv.DictReader(open(os.path.join(OUT, "key.csv")))}
    own = {r["id"]: r for r in csv.DictReader(open(os.path.join(OUT, "hand_scores.csv")))}
    vlm = {r["file"]: r for r in eval_records(load())}
    res = []
    for k in ITEMS + ["posture"]:
        a, b = [], []
        for i, o in own.items():
            v = vlm[key[i]["file"]]
            vv = v.get("checklist", {}).get(k) if k != "posture" else v.get("posture")
            if o[k] == "" or vv is None:
                continue
            a.append(int(o[k])); b.append(int(vv))
        if a:
            po, kp = kappa(a, b)
            res.append(dict(item=k, n=len(a), agreement_pct=round(100 * po, 1), cohen_kappa=round(kp, 2),
                            hand_yes=sum(a), vlm_yes=sum(b)))
    with open(os.path.join(ROOT, "tables", "judge_validation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    for r in res:
        print(r)


if __name__ == "__main__":
    {"make": make, "compare": compare}[sys.argv[1]]()
