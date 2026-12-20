"""Submit comfy/flux_klein_hurdy_gurdy.json to a running ComfyUI (127.0.0.1:8188) and wait for it.

Usage: [LORA_STRENGTH=0] python scripts/comfy_test.py [out.png]
Prints the status, GPU readings while it runs, the execution time and the saved output file
name. Optionally copies the image (pixels only, no metadata) to out.png.
"""
import json, os, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:8188"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=30))


wf = json.load(open(os.path.join(ROOT, "comfy/flux_klein_hurdy_gurdy.json")))
if os.environ.get("LORA_STRENGTH"):  # e.g. LORA_STRENGTH=0 to check that the LoRA is what changes the image
    wf["2"]["inputs"]["strength_model"] = float(os.environ["LORA_STRENGTH"])
req = urllib.request.Request(URL + "/prompt", data=json.dumps({"prompt": wf, "client_id": "flux-finetune-test"}).encode(),
                             headers={"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=30))
except urllib.error.HTTPError as e:
    print("submit failed:", e.code, e.read().decode()[:2000]); sys.exit(1)
pid = r["prompt_id"]
print("prompt_id", pid, flush=True)
t0 = time.time()
while time.time() - t0 < 900:
    time.sleep(10)
    h = get(f"/history/{pid}")
    g = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,power.draw", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    if h:
        v = h[pid]
        st = v["status"]
        print(f"{time.time() - t0:.0f}s status {st.get('status_str')} | {g}")
        for m in st.get("messages", []):
            if m[0] in ("execution_error", "execution_start", "execution_success"):
                print(" ", m[0], json.dumps(m[1])[:1500])
        imgs = [i for o in v.get("outputs", {}).values() for i in o.get("images", [])]
        print("outputs", imgs)
        if imgs and len(sys.argv) > 1:
            from PIL import Image
            import io
            q = f"/view?filename={imgs[0]['filename']}&subfolder={imgs[0]['subfolder']}&type={imgs[0]['type']}"
            im = Image.open(io.BytesIO(urllib.request.urlopen(URL + q).read())).convert("RGB")
            Image.frombytes("RGB", im.size, im.tobytes()).save(sys.argv[1])
            print("saved", sys.argv[1])
        break
    print(f"{time.time() - t0:.0f}s running | {g}", flush=True)
