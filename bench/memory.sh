#!/usr/bin/env bash
# Samples GPU process memory and system memory in use once a second.
#   memory.sh OUT.txt        stop with Ctrl-C (or kill)
while true; do
  gpu=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  used=$(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END {print int((t-a)/1024)}' /proc/meminfo)
  echo "$(date +%s) gpu_process_mib=$gpu system_used_mib=$used" | tee -a "${1:?usage: memory.sh OUT.txt}"
  sleep 1
done
