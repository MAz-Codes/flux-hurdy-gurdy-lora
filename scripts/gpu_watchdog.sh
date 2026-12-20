#!/usr/bin/env bash
# Usage: scripts/gpu_watchdog.sh <pid> [logfile]
# Logs GPU temp/fan/power every second; kills <pid> if fans stay at 0% above 65 C, or temp exceeds 83 C,
# or the GPU disappears (Xid 79). Exits when <pid> exits.
PID=$1; LOG=${2:-logs/gpu_monitor.csv}
echo "time,temp_c,fan_pct,power_w,pstate,util_pct,mem_mib" >> "$LOG"
while kill -0 "$PID" 2>/dev/null; do
  L=$(nvidia-smi --query-gpu=temperature.gpu,fan.speed,power.draw,pstate,utilization.gpu,memory.used --format=csv,noheader,nounits 2>&1)
  if ! [[ "$L" =~ ^[0-9] ]]; then echo "$(date +%T),GPU LOST: $L" >> "$LOG"; kill "$PID"; echo "WATCHDOG: GPU lost" >&2; exit 2; fi
  echo "$(date +%T),$(echo $L | tr -d ' ')" >> "$LOG"
  IFS=', ' read -r T F P S U M <<< "$L"
  if (( T > 83 )) || { (( T > 65 )) && (( ${F%%.*} == 0 )); }; then
    echo "$(date +%T),WATCHDOG KILL temp=$T fan=$F" >> "$LOG"; kill "$PID"; echo "WATCHDOG: temp=$T fan=$F, killed job" >&2; exit 3
  fi
  sleep 1
done
