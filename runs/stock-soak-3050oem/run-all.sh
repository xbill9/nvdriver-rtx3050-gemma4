#!/bin/bash
# Speed test, then one-hour soaks at 0, +2000 and +1000 on the stock driver. Run by stock-soak.service.
# A stage listed in `state` is skipped, so the service resumes after a reboot. Each stage commits and pushes.
set -u
export HOME=/home/xbill PATH=/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin:/sbin
N=$HOME/nvdriver-rtx3050-gemma4; O=runs/stock-soak-3050oem
RIG=$HOME/gemma4-dev/local-llamacpp-3050oem-2b-q4_0
cd $N || exit 1
exec >> $O/log.txt 2>&1
say() { echo "== $(date -Is) $*"; }
push() {
  if grep -rIlE 'AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY' $O; then
    say "possible secret: not committing"; return; fi
  git add -- $O && git commit -qm "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- $O
  git pull -q --rebase --autostash && git push -q || say "push failed; commit is local"
}
stage() {  # name message args...
  local s=$1 msg=$2; shift 2
  grep -qx "$s" $O/state 2>/dev/null && return
  say "start $s"
  python3 -u $O/stocksoak.py "$1" $RIG $O/$s "${@:2}" > $O/$s.out 2>&1; local rc=$?
  say "end $s rc=$rc: $(tail -1 $O/$s.out)"
  echo "$s" >> $O/state
  push "$msg"
}
[[ $(uname -r) == *nova* ]] && { say "nova kernel: stock driver not available"; exit 1; }
if [ ! -e $O/env.txt ]; then
  { uname -r; nvidia-smi --query-gpu=name,driver_version,clocks.max.mem --format=csv,noheader
    b=$(sed -n 's/^LLAMA_SERVER_BIN=//p' $RIG/tpu.env | tr -d '"'); $b --version; } > $O/env.txt 2>&1
fi
stage speed      "Stock driver: --backend-sampling with the +2000 memory offset" speed
stage soak-0     "Stock driver: one-hour soak at offset 0" soak 0 60
stage soak-2000  "Stock driver: one-hour soak at +2000" soak 2000 60
stage soak-1000  "Stock driver: one-hour soak at +1000" soak 1000 60
say "all stages done"
sudo systemctl disable stock-soak.service
