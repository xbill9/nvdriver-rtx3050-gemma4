---
title: "Build a Rust GPU Driver and Serve Gemma 4 on an RTX 3050, Step by Step"
published: false
description: "Build nvdriver, a clean-room Rust kernel driver for NVIDIA GPUs, load it on an 8 GB RTX 3050 beside NVIDIA's own 580 libraries, and serve Gemma 4 E2B on it with llama.cpp."
tags: gemma, nvidia, rust, llamacpp
cover_image: https://raw.githubusercontent.com/xbill9/nvdriver-rtx3050-gemma4/main/docs/devto-cover.708fa03f.jpg
series: "Gemma 4 on a Rust GPU Driver"
---

nvdriver (`nvidia_rs.ko`) is a clean-room, open-source Linux kernel driver for NVIDIA GPUs, written in Rust. It takes the place of NVIDIA's kernel module and runs NVIDIA's own unmodified libraries on top: `libcuda.so`, `nvidia-smi`, and the CUDA programs built for them.

This article provides a step by step guide to building nvdriver, loading it on an 8 GB RTX 3050, and serving Gemma 4 E2B on it with llama.cpp. Nothing is installed over the system's NVIDIA driver, so a reboot goes back to it.

This is the first article in a series. The benchmarks against NVIDIA's own driver are in the next one.

https://github.com/xbill9/nvdriver-rtx3050-gemma4

---

#### What Runs Where?

A CUDA program goes through four layers. nvdriver replaces one of them:

| layer | used here | from |
| --- | --- | --- |
| CUDA program | llama.cpp, serving Gemma 4 E2B | built from source |
| NVIDIA libraries | `libcuda`, `libnvidia-ml` 580.178.04 | NVIDIA's installer, unpacked only |
| **kernel driver** | **`nvidia_rs.ko`** | **nvdriver, built from source** |
| GPU firmware | `gsp_ga10x.bin` 580.178.04 | the same NVIDIA installer |

The version number matters. On this card (GA106, Ampere) nvdriver talks to the GPU firmware's 580.178.04 interface, so the firmware and the libraries both have to be 580.178.04, whatever NVIDIA version the system has installed.

The machine:

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 OEM, 8 GB |
| CPU and memory | Intel i7-5820K, 46 GiB |
| System | Debian sid, kernel 7.4.0-rc7, Secure Boot off |
| nvdriver | commit `0a5f658` (v0.4.0) |
| llama.cpp | commit `7182ef71e`, built with CUDA 13.4 |

---

#### At This Point You Should Have…

- An NVIDIA GPU on nvdriver's [support matrix](https://github.com/nvdriver/nvdriver#gpu-support-matrix)
- Root access, and a way in that needs no monitor on that GPU, such as SSH
- The headers or source tree of the kernel you are running
- `git`, `gcc`, `make`, `python3` and `curl`
- The CUDA toolkit and `cmake`, to build llama.cpp
- Secure Boot off, or your own module-signing key enrolled

---

#### Step 1 — Install the Rust Toolchain

nvdriver pins its compiler in `rust-toolchain.toml`: Rust 1.100.0 with the bare-metal `x86_64-unknown-none` target. Install `rustup`, clone the repository, and check out the commit used here:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

git clone https://github.com/nvdriver/nvdriver.git ~/nvdriver
cd ~/nvdriver
git checkout 0a5f658
rustup toolchain install
```

Inside the repository, `rustc` is now the pinned version:

```plaintext
$ rustc --version
rustc 1.100.0 (0ef1bc386 2026-11-09)
$ rustup target list --installed
x86_64-unknown-linux-gnu
x86_64-unknown-none
```

---

#### Step 2 — Build the Kernel Module

```bash
make -j12 modules
```

This builds against `/lib/modules/$(uname -r)/build`. For a kernel source tree somewhere else, name it:

```bash
make -j12 modules KERNEL_SOURCES=$HOME/linux-7.4-rc7
```

The build took 1 minute 35 seconds on this six-core CPU. It ends by checking the finished module for things kernel code must not contain, such as floating-point registers, and prints `"passed": true`. Four modules come out, and serving a model needs only `nvidia_rs.ko`:

```plaintext
$ ls -la kernel-open/*.ko
-rw-rw-r-- 1 xbill xbill  1102880 Dec 26 09:34 kernel-open/nvidia_rs_drm.ko
-rw-rw-r-- 1 xbill xbill 18808168 Dec 26 09:34 kernel-open/nvidia_rs.ko
-rw-rw-r-- 1 xbill xbill  1912688 Dec 26 09:34 kernel-open/nvidia_rs_modeset.ko
-rw-rw-r-- 1 xbill xbill   244808 Dec 26 09:34 kernel-open/nvidia_rs_peermem.ko
```

---

#### 🔎 Tip: Match the Source Tree to the Running Kernel

The module loads only on the kernel it was built for. Compare its `vermagic` with `uname -r`:

```plaintext
$ /sbin/modinfo kernel-open/nvidia_rs.ko | grep -E '^(vermagic|version)'
version:        0.4.0
vermagic:       7.4.0-rc7-xbill-hsw+ SMP preempt mod_unload
$ uname -r
7.4.0-rc7-xbill-hsw+
```

This matters most with a self-built kernel, where `build` is a link to a git tree that may have moved on since. Commit `0a5f658` builds on 7.4.0-rc7. On source from the 7.5 merge window it stops with this error, because a kernel structure changed:

```plaintext
error: 'const struct proc_ops' has no member named 'proc_write'; did you mean 'proc_write_buf'?
```

---

#### Step 3 — Unpack NVIDIA's 580.178.04 Libraries

Download NVIDIA's installer and extract it without installing it:

```bash
mkdir -p ~/nvidia-run && cd ~/nvidia-run
V=580.178.04
curl -O https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run
curl -O https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run.sha256sum
sha256sum -c NVIDIA-Linux-x86_64-$V.run.sha256sum
sh NVIDIA-Linux-x86_64-$V.run --extract-only --target ~/nvidia-run/$V
```

Then make a directory of links with the names programs look for:

```bash
L=~/nvidia-run/580lib; mkdir -p $L
for f in libcuda libnvidia-ml libnvidia-ptxjitcompiler libnvidia-nvvm libnvidia-gpucomp; do
  ln -sf ~/nvidia-run/$V/$f.so.$V $L/$f.so.1
done
ln -sf $L/libcuda.so.1 $L/libcuda.so
ln -sf $L/libnvidia-ml.so.1 $L/libnvidia-ml.so
```

---

#### 🔎 Tip: Link the JIT Compiler Too

`libcuda` loads `libnvidia-ptxjitcompiler` when a program compiles GPU code at run time. Without the 580 link, it picks up the system's version and crashes. On this machine that was 615.78.08:

```plaintext
traps: python3[11241] general protection fault ... in libnvidia-ptxjitcompiler.so.615.78.08
```

All five links in Step 3 keep every library at one version.

---

#### Step 4 — Install the GPU Firmware

The card runs its own firmware, which the driver loads at start. It is one 75 MB file from the same installer:

```bash
sudo install -d -m 755 /lib/firmware/nvidia/580.178.04
sudo install -m 644 ~/nvidia-run/580.178.04/firmware/gsp_ga10x.bin /lib/firmware/nvidia/580.178.04/
```

The path carries the version number, so it sits beside any other NVIDIA firmware on the system. This is the only file the guide adds outside your home directory.

---

#### Step 5 — Free the GPU

One driver can hold the card at a time. Do this over SSH, since the screen attached to this GPU can go dark.

Stop the desktop and anything using CUDA, then unload the current driver. For NVIDIA's own modules:

```bash
sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia
```

`rmmod` names any module that is not loaded, and that message is safe to ignore. A module that is "in use" still has a program on it.

On a UEFI machine the boot console may also hold part of the card's memory. Release it if it is there:

```bash
F=/sys/bus/platform/drivers/efi-framebuffer
[ -e $F/efi-framebuffer.0 ] && echo efi-framebuffer.0 | sudo tee $F/unbind
```

Check that the card has no driver. This should print nothing:

```bash
lspci -k -s 01:00.0 | grep 'in use'
```

`01:00.0` is this machine's address for the GPU. `lspci | grep -i nvidia` shows yours.

---

#### Step 6 — Load the Rust Driver

```bash
cd ~/nvdriver
sudo insmod kernel-open/nvidia_rs.ko runtime_engines=1 'pci_target=*'
```

`runtime_engines=1` turns on the parts CUDA needs, and `pci_target=*` lets the driver take any supported NVIDIA card it finds. The card now belongs to the Rust driver:

```plaintext
$ lspci -k -s 01:00.0 | grep 'in use'
	Kernel driver in use: nvidia_rs
$ sudo dmesg | grep nvidia_rs | tail -2
[68171.868589] nvidia_rs 0000:01:00.0: Rust PCI/DMA preparation complete; runtime engines armed for first open
[68171.868645] nvidia_rs: /dev/nvidia-rsctl protocol 2 (runtime_engines=1)
```

nvdriver creates device files under its own names. A script from the repository maps them to the `/dev/nvidia*` names that NVIDIA's libraries open:

```bash
sudo bash tools/bind_dev_nodes.sh --bind
```

---

#### Step 7 — Check It With nvidia-smi

Point this shell at the 580 tools and libraries. Every command from here on runs in the same shell:

```bash
export PATH=~/nvidia-run/580.178.04:$PATH
export LD_LIBRARY_PATH=~/nvidia-run/580lib
```

The first program to open the card starts its firmware:

```plaintext
$ nvidia-smi --query-gpu=name,driver_version,pstate,clocks.max.sm,clocks.max.mem,power.limit --format=csv
name, driver_version, pstate, clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA GeForce RTX 3050 OEM, 580.178.04, P0, 2100 MHz, 7001 MHz, 120.00 W
```

That is NVIDIA's own `nvidia-smi`, reading the card through the Rust driver.

---

#### Step 8 — Check CUDA Before Loading a Model

`cudatest.py` is a small CUDA check that needs only Python. It compiles a GPU program, adds two arrays of 16 million numbers on the card, copies the result back, and compares every one with the CPU's answer:

```plaintext
$ python3 runs/nvdriver-setup-3050oem/cudatest.py ~/nvidia-run/580lib/libcuda.so.1
driver API 13000, NVIDIA GeForce RTX 3050 OEM, 7839 MiB, sm_86
vadd 16777216 floats: 0.963 ms/launch, 209.1 GB/s effective
checked 16777216 results, mismatches: 0
```

Zero mismatches means memory, copies, run-time compilation and launches all work. The script is in [this article's repository](https://github.com/xbill9/nvdriver-rtx3050-gemma4).

---

#### Step 9 — Build llama.cpp With CUDA

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp && git checkout 7182ef71e
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j10 --target llama-server
```

`86` is the RTX 30 series. Keep a number after `-j`: a bare `-j` starts an unlimited number of CUDA compile jobs and can run the machine out of memory.

The build took about 10 minutes here. There is nothing specific to nvdriver in it. The `llama-server` used here was built with CUDA 13.4 for NVIDIA's driver and ran on nvdriver unchanged. An existing CUDA build should be tried first.

---

#### Step 10 — Download Gemma 4 E2B

Two files: the model, and a small drafter that guesses tokens ahead for the model to check:

```bash
pip install -U huggingface_hub
hf download xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf gemma-4-E2B-it-q4_0-exact.gguf --local-dir ~/models
hf download xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf --local-dir ~/models
```

Check them against the files used here:

```bash
cd ~/models && sha256sum -c <<'SUMS'
419db9a6bf3bc15d770c85ccf9216827aa88c64fe8f3d72fbe5674f48efe2dc8  gemma-4-E2B-it-q4_0-exact.gguf
060f5a0158f8120d25137866b90e04e21cd0d2d23de1db7a9cc3b7f00e60bd11  gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf
SUMS
```

---

#### Step 11 — Serve Gemma 4 on the Rust Driver

In the shell from Step 7:

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/gemma-4-E2B-it-q4_0-exact.gguf \
  --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off \
  -ot 'per_layer_token_embd\.weight=CUDA0'
```

| flag | what it does |
| --- | --- |
| `-ngl 99` | puts every layer on the GPU |
| `-c 8192` | 8,192 tokens of context |
| `-fa 1` | flash attention |
| `--reasoning off` | answers without a thinking section |
| `-ot 'per_layer_token_embd…=CUDA0'` | keeps Gemma 4's large per-layer embedding table on the GPU too |

The server is ready when it prints:

```plaintext
llama_server: model loaded
llama_server: listening on http://127.0.0.1:8099
```

---

#### Step 12 — Ask It Something

From another terminal:

```bash
curl -s http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "List the planets of the solar system with one fact about each."}],
  "max_tokens": 256, "temperature": 0}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

The reply begins:

```plaintext
Here are the planets of our solar system, in order from the Sun, along with one interesting fact about each:

**1. Mercury**
* **Fact:** Mercury has the most extreme temperature variations in the solar system, with surface temperatures ranging from scorching hot during the day to freezing cold at night.

**2. Venus**
* **Fact:** Venus is the hottest planet in the solar system, even though Mercury is closer to the Sun. This is due to a runaway greenhouse effect caused by its thick, toxic atmosphere.
```

Gemma 4 is answering on a GPU run by a Rust kernel driver. The server uses 2,772 MiB of the card's 8 GB.

---

#### Step 13 — Turn On the Drafter

Stop the server with Ctrl-C and add the drafter to the same command:

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/gemma-4-E2B-it-q4_0-exact.gguf \
  --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off \
  -ot 'per_layer_token_embd\.weight=CUDA0' \
  -md ~/models/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf \
  --spec-type draft-mtp -ngld all --spec-draft-n-max 2
```

The log names the second model as it loads:

```plaintext
common_speculative_init_result: loading draft model '.../models/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf'
```

A line saying `Gemma4Assistant requires ctx_other to be set` also appears. llama.cpp marks it as normal during memory fitting. With the drafter, the server uses 2,852 MiB.

---

#### Going Back to NVIDIA's Driver

The simple way is a reboot. `insmod` lasts until the machine restarts, and the system's own driver loads as before.

To unload nvdriver without a reboot, stop the server, remove the device files, detach the card, then remove the module:

```bash
sudo bash ~/nvdriver/tools/bind_dev_nodes.sh --unbind
echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind
sudo rmmod nvidia_rs
```

The module can report "in use" for a short while after the card is detached. Wait a few seconds and run `rmmod` again.

Then load NVIDIA's own modules:

```bash
sudo modprobe nvidia-drm
sudo modprobe nvidia-uvm
```

In a new shell, without the Step 7 paths, the system's driver answers again:

```plaintext
$ nvidia-smi --query-gpu=name,driver_version,pstate --format=csv,noheader
NVIDIA GeForce RTX 3050 OEM, 615.78.08, P0
```

---

#### If Something Goes Wrong

| symptom | check |
| --- | --- |
| the build stops in a `.c` file | does the kernel source match `uname -r`? |
| `insmod`: invalid module format | `vermagic` against `uname -r` |
| `insmod`: key was rejected | Secure Boot is on, so the module needs signing |
| `lspci` shows another driver | Step 5, then load again |
| `nvidia-smi` reports a version mismatch | `PATH` and `LD_LIBRARY_PATH` from Step 7 |
| a CUDA program crashes at start | the `libnvidia-ptxjitcompiler` link from Step 3 |

---

#### Summary

The goal of this article was to build a Rust GPU driver and serve Gemma 4 with it on an RTX 3050. The key to the solution was keeping NVIDIA's libraries and firmware at the one version the driver speaks, 580.178.04, in a directory of their own. The results were:

- 🟢 nvdriver built from source in 1 minute 35 seconds.
- 🟢 NVIDIA's own `nvidia-smi` and `libcuda` ran on it unmodified.
- 🟢 The CUDA check returned 16,777,216 results with zero mismatches.
- 🟢 NVIDIA's own driver loaded again afterwards, without a reboot.
- 🟢 llama.cpp served Gemma 4 E2B, with and without the drafter, from a build made for NVIDIA's driver.
- ⚠️ The libraries and firmware must be 580.178.04 on this card.
- ⚠️ The kernel source has to match the running kernel.

Scope: one RTX 3050 OEM in one Debian sid machine, kernel 7.4.0-rc7, nvdriver `0a5f658`, on 2026-12-22 and 2026-12-26. The kernel was built with Rust support; nvdriver's install guide asks only for kernel headers, and a kernel without Rust support was not tested. Display output through nvdriver was not tested.

The next article puts the two drivers side by side on the same card: speed, clock settings, and where the time goes in each token.

The strategy for serving Gemma 4 on an independent GPU driver was validated with an incremental step by step approach.

---

#### References

- [nvdriver-rtx3050-gemma4 on GitHub](https://github.com/xbill9/nvdriver-rtx3050-gemma4)
- [nvdriver on GitHub](https://github.com/nvdriver/nvdriver)
- [nvdriver installation guide](https://github.com/nvdriver/nvdriver/blob/master/docs/INSTALL.md)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Exact Q4_0 GGUF of Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 drafter for Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)
