#!/usr/bin/env bash
# Usage: scripts/run_gpu.sh <name> <python script> [args...]
# Runs a job as its own systemd user unit (flux-<name>) so that if systemd-oomd fires, it kills this job
# and not the shell that started it. Starts the temperature/fan/Xid watchdog, blocks until the job
# ends, then prints a summary. Logs: logs/<name>.log and logs/<name>_gpu.csv.
# FLUX_VENV=.venv-aitk selects the training venv (default .venv-train).
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift
UNIT="flux-$NAME"
if journalctl -k -b -q --no-pager -g Xid 2>/dev/null | grep -q Xid; then
  echo "refusing to start: an NVIDIA Xid was logged this boot; reboot first" >&2; exit 1
fi
mkdir -p logs
systemctl --user reset-failed "$UNIT" 2>/dev/null
systemd-run --user --unit="$UNIT" --collect --quiet --working-directory="$PWD" --setenv=FLUX_VENV="${FLUX_VENV:-.venv-train}" \
  bash -c "source scripts/env.sh && exec python $* > logs/$NAME.log 2>&1"
sleep 2
PID=$(systemctl --user show -p MainPID --value "$UNIT")
[ "${PID:-0}" != 0 ] && scripts/gpu_watchdog.sh "$PID" "logs/${NAME}_gpu.csv" &
while systemctl --user is-active --quiet "$UNIT"; do sleep 5; done
# --collect removes the unit when it stops, so read the result from the journal
echo "unit result: $(journalctl --user -b -q --no-pager -u "$UNIT" --since "-${SECONDS}s" | grep -oE "Failed with result '[^']+'|Deactivated successfully|Consumed" | tail -1 | sed 's/^Consumed$/finished (no failure logged)/')"
tail -c 400 "logs/$NAME.log"; echo
awk -F, 'NR>1 && $2~/^[0-9]/{if($2+0>t)t=$2; if($3+0>f)f=$3; if($4+0>p)p=$4} END{print "gpu max: "t" C, fan "f"%, "p" W"}' "logs/${NAME}_gpu.csv" 2>/dev/null
journalctl -b -q --no-pager --since "-30min" | grep -E "systemd-oomd.*Killed|Xid" | tail -2
