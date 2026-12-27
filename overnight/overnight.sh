#!/bin/bash
# Overnight runs on host gpu, driven by systemd (nvdriver-overnight.service), resumable across a reboot.
# Stages are recorded in overnight/state; a stage already listed there is skipped.
#   stock boot:  A1 accuracy with/without --backend-sampling (resumes partial files)
#                A2 stock driver memory offset through NVML (stockoc.py: 0 1000 2000 0)
#                A3 commit + push, one-time boot into the nova kernel
#   nova boot:   B1 nvidia_rs plain-decode + drafter traces (deep dive arm 2-rs)
#                B2 one hour at +2000 memory on nvidia_rs, drafter + --backend-sampling, byte checks
#                B3 commit + push, disable this service, reboot back to the stock kernel
set -u
U=/home/xbill; D=$U/nvdriver-rtx3050-gemma4/overnight; ST=$D/state; N=$U/nvdriver-rtx3050-gemma4
RIG=$U/gemma4-dev/local-llamacpp-3050oem-2b-q4_0; G=$RIG/benchmarks/runs
exec >> $D/log.txt 2>&1
export HOME=$U PATH=/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin:/sbin
done_() { grep -qx "$1" $ST 2>/dev/null; }
mark() { echo "$1" >> $ST; echo "== $(date -Is) done $1"; }
say() { echo "== $(date -Is) $*"; }
copy_clean() { rsync -a --exclude '*.nsys-rep' --exclude '*.sqlite' --exclude '__pycache__' --exclude '*.partial' "$1"/ "$2"/; }
push_repo() {  # dir message [paths...]
  local dir=$1 msg=$2; shift 2
  if (cd $dir && grep -rIlE 'AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY' -- "$@"); then
    say "possible secret in $dir $*: not committing"; return
  fi
  (cd $dir && git add -- "$@" && git commit -qm "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; git pull -q --rebase --autostash && git push -q) || say "commit/push in $dir: nothing to commit or push failed"
}
NOVA_ENTRY="gnulinux-advanced-3acc3fbe-0d3d-4f00-89b5-7af4b54b9acf>gnulinux-7.4.0-rc7-xbill-hsw-nova+-advanced-3acc3fbe-0d3d-4f00-89b5-7af4b54b9acf"
say "start, kernel $(uname -r), state: $(tr '\n' ' ' < $ST 2>/dev/null)"

if [[ $(uname -r) != *nova* ]]; then
  if ! done_ A1; then
    say "A1 accuracy"
    A=$G/2026-12-26-accuracy-bs-3050oem
    (cd $A && GEN_EVAL_RESUME=1 bash run.sh >> run.out 2>&1)
    copy_clean $A $N/runs/accuracy-bs-3050oem
    push_repo $U/gemma4-dev "local-llamacpp-3050oem-2b-q4_0: GSM8K and BFCL with and without --backend-sampling" $A
    push_repo $N "Accuracy with and without --backend-sampling" runs/accuracy-bs-3050oem
    mark A1
  fi
  if ! done_ A2; then
    say "A2 stock NVML memory offset"
    O=$N/runs/stock-nvml-memoc-3050oem
    { uname -r; nvidia-smi --query-gpu=name,driver_version,pstate,clocks.max.mem --format=csv,noheader; python3 $O/nvml-mem.py get; } > $O/env.txt 2>&1
    (cd $O && python3 -u stockoc.py $RIG . 0 1000 2000 0 > run.out 2>&1)
    sudo python3 $O/nvml-mem.py set 0 >> $O/run.out 2>&1
    push_repo $N "Stock 615.78.08: memory clock offset through NVML" runs/stock-nvml-memoc-3050oem
    mark A2
  fi
  if ! done_ A3; then
    mark A3
    say "rebooting into the nova kernel"
    sudo grub-reboot "$NOVA_ENTRY"
    sudo systemctl reboot
    exit 0
  fi
  say "stock kernel and stages A done; nothing to do"
  exit 0
fi

# nova kernel
if [ -e /sys/bus/platform/drivers/efi-framebuffer/efi-framebuffer.0 ]; then
  echo efi-framebuffer.0 | sudo tee /sys/bus/platform/drivers/efi-framebuffer/unbind > /dev/null
fi
if [ -e /sys/bus/pci/drivers/NovaCore/0000:01:00.0 ]; then echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/NovaCore/unbind > /dev/null; fi
sudo modprobe -r nova_core 2>/dev/null || true
lspci -k -s 01:00.0 | grep -E 'in use|modules' || true
if ! done_ B1; then
  say "B1 nvidia_rs traces"
  DD=$G/2026-12-22-deepdive-3050oem
  P2=0 bash $DD/trace.sh $DD/ab/2-rs rs
  (cd $DD && timeout 1800 python3 summarize_ab.py > ab-summary.txt 2>&1)
  cp $DD/ab-summary.txt $N/runs/deepdive-3050oem/ab-summary.txt
  copy_clean $DD/ab/2-rs $N/runs/deepdive-3050oem/ab/2-rs
  push_repo $N "nvidia_rs plain-decode and drafter traces, same boot method" runs/deepdive-3050oem
  mark B1
fi
if ! done_ B2; then
  say "B2 soak at +2000"
  O=$N/runs/soak-3050oem
  sudo P2=1 bash $G/2026-12-22-deepdive-3050oem/switch.sh rs > $O/switch.txt 2>&1
  export PATH=$U/nvidia-run/580.178.04:$PATH LD_LIBRARY_PATH=$U/nvidia-run/580lib
  { uname -r; nvidia-smi --query-gpu=name,driver_version,pstate,clocks.max.mem --format=csv,noheader; cat /sys/module/nvidia_rs/parameters/disable_cuda_p2; git -C ~/llama.cpp log -1 --format='llama.cpp %h'; } > $O/env.txt 2>&1
  (cd $O && python3 -u soak.py $RIG . 2000 60 > run.out 2>&1)
  push_repo $N "One hour at +2000 memory on nvidia_rs, byte-checked" runs/soak-3050oem
  mark B2
fi
for r in $U/gemma4-dev $N; do (cd $r && git pull -q --rebase --autostash && git push -q) || say "final push in $r failed"; done
mark B3
sudo systemctl disable nvdriver-overnight.service
say "all stages done, rebooting to the stock kernel"
sudo systemctl reboot
