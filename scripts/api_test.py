"""End-to-end test of api/app.py: start the server, wait for /health, send requests, stop it.

Run under the watchdog: scripts/run_gpu.sh api_test scripts/api_test.py
Writes api/test/*.png and api/test/results.json: load time, per-request time, peak RAM and GPU memory (not committed).
"""
import json, os, signal, subprocess, sys, threading, time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "api", "test")
URL = "http://127.0.0.1:8000"
STREET = "a street musician playing a mzgurdy hurdy-gurdy in a busy city square, daylight"
CASES = [  # (name, body): first request encodes the prompt, the second reuses the cached embedding
    ("street_s100_x1.0", {"prompt": STREET, "seed": 100, "lora_scale": 1.0}),
    ("street_s100_x1.0_cached", {"prompt": STREET, "seed": 100, "lora_scale": 1.0}),
    ("street_s100_x0", {"prompt": STREET, "seed": 100, "lora_scale": 0.0}),
]


def rss_gb(pid):
    total = 0
    for p in [pid] + [int(c) for c in open(f"/proc/{pid}/task/{pid}/children").read().split()]:
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS"):
                    total += int(line.split()[1])
        except FileNotFoundError:
            pass
    return total / 1e6


def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def main():
    os.makedirs(OUT, exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1", "--port", "8000"],
                              cwd=ROOT, stdout=sys.stdout, stderr=sys.stderr)
    peak = {"ram_gb": 0.0, "gpu_mib": 0}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak["ram_gb"] = max(peak["ram_gb"], rss_gb(server.pid))
            peak["gpu_mib"] = max(peak["gpu_mib"], gpu_mib())
            time.sleep(1)

    threading.Thread(target=sample, daemon=True).start()
    t0 = time.time()
    results = {"cases": []}
    try:
        while True:
            if server.poll() is not None:
                raise SystemExit(f"server exited with code {server.returncode}")
            try:
                h = requests.get(URL + "/health", timeout=5).json()
                if h["status"] == "ok":
                    break
            except requests.ConnectionError:
                pass
            time.sleep(3)
        results["health"] = h
        results["ready_s"] = round(time.time() - t0, 1)
        print("ready", results["ready_s"], h, flush=True)
        for name, body in CASES:
            t = time.time()
            r = requests.post(URL + "/generate", json=body, timeout=900)
            r.raise_for_status()
            path = os.path.join(OUT, name + ".png")
            open(path, "wb").write(r.content)
            case = {"name": name, "body": body, "wall_s": round(time.time() - t, 1),
                    "headers": {k: v for k, v in r.headers.items() if k.lower().startswith("x-")},
                    "bytes": len(r.content)}
            results["cases"].append(case)
            print(json.dumps(case), flush=True)
        bad = requests.post(URL + "/generate", json={"prompt": "", "seed": 1}, timeout=30)
        results["validation_status_for_empty_prompt"] = bad.status_code
    finally:
        stop.set()
        server.send_signal(signal.SIGINT)
        server.wait(timeout=60)
    results["peak_ram_gb"] = round(peak["ram_gb"], 1)
    results["peak_gpu_mib"] = peak["gpu_mib"]
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "cases"}), flush=True)


if __name__ == "__main__":
    main()
