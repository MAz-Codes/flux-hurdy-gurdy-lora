#!/usr/bin/env sh
# Start the server first:  source scripts/env.sh && uvicorn api.app:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "a street musician playing a mzgurdy hurdy-gurdy in a busy city square, daylight", "seed": 100, "lora_scale": 1.0, "steps": 50, "width": 1024, "height": 1024}' \
  -D - -o hurdy_gurdy.png
