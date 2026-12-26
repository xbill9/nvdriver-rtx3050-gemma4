---
title: "An Independent Rust GPU Driver Holds Its Own Against NVIDIA's, and the Biggest Gain Was in llama.cpp"
published: false
description: "nvdriver, a clean-room Rust kernel driver for NVIDIA GPUs, served Gemma 4 E2B at the same speed as NVIDIA's own driver on an RTX 3050, in the same boot. Its clock controls added up to 8.6%. One llama.cpp flag added 11.7%."
tags: gemma, llamacpp, nvidia, rust
---

nvdriver (`nvidia_rs.ko`) is a clean-room, MIT-licensed Linux kernel driver for NVIDIA GPUs, written in Rust. It loads in place of NVIDIA's kernel module and runs NVIDIA's own unmodified userspace on top: `libcuda.so`, `nvidia-smi`, and every CUDA program built for them.

This article puts it under a real workload: Gemma 4 E2B served by llama.cpp on an RTX 3050, with a speculative-decoding drafter, measured against NVIDIA's own 615.78.08 driver. The two drivers were swapped in the same boot, so the kernel, the card and the model stayed fixed while only the driver changed.

It matched NVIDIA's driver on every measure taken. Its clock controls added up to 8.6%. Profiling then found where the time goes, and one llama.cpp flag added more than all of the driver settings together.

This article provides a step by step guide to loading nvdriver beside NVIDIA's driver, comparing the two, tuning the card's clocks, and finding where a generated token's time goes.

https://github.com/xbill9/nvdriver-rtx3050-gemma4

---

#### The Findings

**The Rust driver serves at NVIDIA's speed.** In one boot, with the GPU moved between the two drivers four times, every launch, sync and copy operation measured within 3%, and every benchmark within 0.6%. All responses were byte-identical across all four runs.

**Its clock controls add up to 8.6%.** nvdriver can keep the card at full memory speed during CUDA work, and it exposes memory and core clock offsets. A +2000 memory offset raised generation from 112.7 to 122.4 tokens per second without the drafter.

**Past its limit, the memory overclock changes answers with no error.** At +2500 every response changed wording, with no crash and nothing in the kernel log. Only a byte-for-byte comparison caught it.

**The drafter gained little because the CPU was picking tokens.** During each drafting step the GPU sat idle 27% of the time on both drivers, while the CPU filled and sorted a 262,144-entry table for every token it checked.

**One llama.cpp flag added 11.7%.** `--backend-sampling` moves token picking onto the GPU: 152.4 to 170.3 tokens per second with the drafter, with identical output.

**Everything together: 174.2 tokens per second against NVIDIA's 151.3, 1.15x.**

- 🟢 nvdriver runs llama.cpp at stock speed on this card, with byte-identical output.
- 🟢 Turn on `--backend-sampling` on either driver: it is the largest single gain here.
- ⚠️ Memory overclocks can change answers without any error. Compare output byte for byte before trusting one.
- ⚠️ On this card, nvdriver's Ampere path speaks NVIDIA's 580.178.04 firmware interface, so it needs 580 userspace beside the system's own.

---

#### At This Point You Should Have…

- A Linux machine with an NVIDIA GPU that nvdriver supports, and a kernel built with Rust support.
- NVIDIA's driver installed and working, to compare against.
- llama.cpp built with CUDA, and a GGUF model to serve.
- Root access: loading and unloading kernel modules needs it.

---

#### What Is Running Where?

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 OEM (GA106, Ampere), 8 GB GDDR6, 120 W, PCIe gen3 x8 link |
| Host | Intel i7-5820K, ASUS X99-A, 46 GiB, Debian sid |
| Kernel | 7.4.0-rc7 with Rust support |
| Stock driver | NVIDIA 615.78.08 (open kernel module), built against the same kernel |
| Rust driver | nvdriver `0a5f658` (v0.4.0) with NVIDIA 580.178.04 userspace and firmware |
| Server | llama.cpp `d1044bc82`, CUDA 13.4 |
| Model | Gemma 4 E2B-it QAT, exact Q4_0 GGUF, with Google's E2B assistant drafter as exact Q4_0, 2 drafted tokens |

Every request ran one at a time, with replies of 256 tokens and the prompt cache off. Speeds are the geometric mean over six prompts (code, chat, story, explanation, facts, summary), the median of three greedy runs each.

---

#### Step 1 — Loading nvdriver Beside NVIDIA's Driver

nvdriver builds out of tree against the kernel source:

```bash
make modules KERNEL_SOURCES=~/linux-nova
```

It loads with `insmod`, then a helper script points the `/dev/nvidia*` nodes at it:

```bash
sudo insmod kernel-open/nvidia_rs.ko runtime_engines=1 'pci_target=*'
sudo bash tools/bind_dev_nodes.sh --bind
```

On this card the Ampere code path talks to the GPU firmware's 580.178.04 interface. NVIDIA's 580.178.04 `.run` installer was extracted, not installed, and its libraries point to it only for programs run on nvdriver:

```bash
PATH=~/nvidia-run/580.178.04:$PATH LD_LIBRARY_PATH=~/nvidia-run/580lib nvidia-smi
```

llama.cpp built with CUDA 13.4 ran on the 580 libraries unchanged.

NVIDIA's own kernel module also builds against the same tree, and loads by hand with `insmod`, with nothing installed. `switch.sh` moves the GPU from one driver to the other:

```bash
sudo bash switch.sh stock   # NVIDIA 615.78.08
sudo bash switch.sh rs      # nvdriver
```

---

#### 🔎 Tip: Unbind Before You Unload

nvdriver holds the GPU while it is bound, so `rmmod` fails until the device is unbound:

```bash
echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind
```

The unbind starts the GPU firmware's shutdown, which finishes a moment later. Both modules report "in use" for a short while after their last user exits, so `switch.sh` retries `rmmod` for up to a minute.

---

#### Step 2 — Same Card, Two Drivers

First, each driver in its own boot, with llama.cpp serving as the rig does day to day:

| | NVIDIA 615.78.08 | nvdriver | ratio |
| --- | ---: | ---: | ---: |
| greedy, no drafter | 110.0 tok/s | 110.5 | 1.005 |
| greedy, drafter | 151.3 | 152.3 | 1.006 |
| sampled, drafter | 147.8 | 148.7 | 1.006 |

Acceptance of drafted tokens was 0.461 on both, and all 72 responses were byte-identical across the drivers.

Then the same boot, in the order stock, nvdriver, stock, nvdriver, with nvdriver set to NVIDIA's default power behaviour:

| | stock (2 runs) | nvdriver (2 runs) | nvdriver / stock |
| --- | ---: | ---: | ---: |
| launch one kernel and wait | 4.73 µs | 4.84–4.89 µs | 1.029 |
| launch a 1,044-kernel CUDA graph | 2.61 µs | 2.50 µs | 0.958 |
| copy 1 MB / 3 MB to the host | 162.8 / 481 µs | 162.7–162.8 / 481 µs | 1.000 |
| `llama-bench` prompt, 512 tokens | 4,233 tok/s | 4,225 | 0.998 |
| `llama-bench` generation, 128 tokens | 118.8 | 118.6 | 0.999 |
| serving, drafter | 151.5 | 151.7 | 1.001 |

The latency test (`lat2.cu`) times the operations llama.cpp does for every token: a kernel launch, a CUDA graph launch, and copies of the model's scores back to the CPU.

---

#### Step 3 — Full Memory Speed During CUDA Work

NVIDIA's driver runs CUDA work in the P2 power state, with the memory at 6,800 MHz of its 7,001 maximum. nvdriver's `disable_cuda_p2=1` keeps the card in P0 at 7,000 MHz:

```bash
sudo insmod kernel-open/nvidia_rs.ko runtime_engines=1 'pci_target=*' disable_cuda_p2=1
```

| | `disable_cuda_p2=0` | `=1` | ratio |
| --- | ---: | ---: | ---: |
| no drafter | 110.5 tok/s | 112.5 | 1.018 |
| drafter | 151.8 | 152.4 | 1.004 |

Mean power stayed at 95.6 W, and all 72 responses were byte-identical.

---

#### Step 4 — Memory Clock Offset

`mem_clk_offset_mhz` is writable while the driver runs. A write of N raises the memory clock `nvidia-smi` reports by N/2 MHz:

```bash
echo 2000 | sudo tee /sys/module/nvidia_rs/parameters/mem_clk_offset_mhz
```

`memoc.py` steps it up with the drafter off. At each step it compares every response with the first step's, and stops at the first changed response or kernel-log error:

| offset | memory clock | tok/s | x +0 | identical |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7,000 MHz | 112.7 | 1.000 | 24 / 24 |
| +1000 | 7,500 | 117.7 | 1.045 | 24 / 24 |
| +2000 | 8,000 | 122.4 | 1.086 | 24 / 24 |
| +2250 | 8,125 | 123.4 | 1.096 | 24 / 24 |
| +2500 | 8,250 | 124.4 | 1.106 | **0 / 24** |

Each +250 MHz adds about 2%. With the drafter on, +2000 gives 156.2 against 152.4 tok/s, 1.025x. Power rises from 91 to 97 W.

---

#### 🔎 Tip: Check an Overclock by Its Output

At +2500 the server ran, generation was 10.6% faster, and the kernel log stayed clean. Every response came back fluent and plausible, and every one was different. In the greedy answer to "List the planets of the solar system with one fact about each", Olympus Mons lost "and tallest mountain" and Jupiter lost its Great Red Spot.

Greedy decoding gives the same text every time on a stable card, so a byte-for-byte comparison against a run at stock clocks is a cheap test of an overclock. This card ran +2250 clean; +2000 leaves one step of margin.

---

#### Step 5 — Core Clock Offset

`gpc_clk_offset_mhz` raises the core clock by N MHz:

| offset | core clock under load | prompt, 512 tokens | prompt, 2,048 | generation | identical |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 1,890–1,905 MHz | 4,211 tok/s | 4,087 | 112.6 | 24 / 24 |
| +100 | 1,987–2,002 | 1.030x | 1.031x | 1.010x | 24 / 24 |
| +200 | 2,085–2,100 | 1.058x | 1.061x | 1.019x | 24 / 24 |

The core clock under load rose 10.2%. Reading the prompt gained 6%, and generation 2%. +200 was the highest step tried.

---

#### Step 6 — Where a Token's Time Goes

The memory and core steps give two slopes. Fitted together, they split the 8.87 ms of one generated token:

| part of a token | ms | share |
| --- | ---: | ---: |
| follows the memory clock | 5.57 | 63% |
| follows the core clock | 1.73 | 20% |
| follows neither | 1.57 | 18% |

An Nsight Systems trace of generation shows where that third part comes from. Of the GPU's 8.13 ms per token, 6.78 ms are 242 matrix-vector kernels at 28 µs each, and 1.36 ms are 699 small kernels of 1–9 µs each for norms, attention and rope. Short kernels like these spend much of their time starting and finishing, which a faster clock shortens little; that is the likely source of the part that follows neither clock (inferred, not measured per kernel).

---

#### Step 7 — Why the Drafter Gained Little

A drafter only pays if checking several drafted tokens costs about as much as generating one. `llama-bench` measured one pass of the main model over 1 to 8 tokens:

| tokens checked | 1 | 2 | 3 | 4 | 5 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 9.05 | 8.98 | 9.86 | 10.80 | 11.49 | 15.48 |
| x one token | 1.00 | 0.99 | 1.09 | 1.19 | 1.27 | 1.71 |

Each token past 2 adds about 9%, which is why 2 drafted tokens beats 3 or 4.

Splitting a step with 2 drafted tokens, from the measured speed and acceptance: the check of 3 tokens takes 9.70 ms, and drafting takes 3.00 ms, for 12.70 ms in all. With drafting free, the step would run at 198 tok/s.

The trace shows the GPU idle 4.06 ms of a 14.73 ms step on nvdriver, and 4.08 of 14.91 on NVIDIA's driver. CPU samples taken inside those gaps show what the serving thread was doing:

| CPU work while the GPU waits | share |
| --- | ---: |
| `set_logits`: filling a 262,144-entry table for each token checked | 24.6% |
| partial sort of that table | 10.5% |
| waiting on syncs and copies, including 3 MB of scores per step | 26% |
| `cudaGraphLaunch` | 15% |

Gemma 4's vocabulary has 262,144 tokens, and llama.cpp picks the next token on the CPU by default. On this six-core Haswell-E CPU, that work is a large part of a step.

---

#### Step 8 — Picking Tokens on the GPU

llama.cpp's `--backend-sampling` (experimental upstream) moves token picking onto the GPU:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -fa 1 \
  -md gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf --spec-type draft-mtp --spec-draft-n-max 2 \
  --backend-sampling
```

| | without | with `--backend-sampling` | ratio | identical |
| --- | ---: | ---: | ---: | ---: |
| no drafter (nvdriver) | 112.6 tok/s | 120.2 | 1.067 | 6 / 6 |
| drafter (nvdriver) | 152.4 | 170.3 | 1.117 | 6 / 6 |
| no drafter (NVIDIA) | 110.5 | 117.8 | 1.066 | 6 / 6 |
| drafter (NVIDIA) | 151.5 | 169.8 | 1.121 | 6 / 6 |

With token picking on the GPU, 2 drafted tokens still gave the best speed: 170.6 tok/s, against 162.8 with 3 and 151.3 with 4. A confidence cutoff (`--spec-draft-p-min 0.8`) lowered it to 143–144.

---

#### Compare and Contrast

| setting, drafter on | tok/s | x NVIDIA as served |
| --- | ---: | ---: |
| NVIDIA 615.78.08, as served | 151.3 | 1.000 |
| nvdriver, default | 152.3 | 1.006 |
| nvdriver, P0 + memory +2000 | 156.2 | 1.032 |
| NVIDIA + `--backend-sampling` | 169.8 | 1.122 |
| **nvdriver, P0 + memory +2000 + `--backend-sampling`** | **174.2** | **1.151** |

Without the drafter, the same settings give 131.2 against 110.0 tok/s, 1.193x.

---

#### So, Which One?

For llama.cpp on this card, the driver makes no difference to speed at default settings. nvdriver earns its place with what it opens up: full memory speed during CUDA work and live clock offsets, worth 3.2% with the drafter and 11.3% without it. `--backend-sampling` is worth more than both, works on either driver, and is a single flag.

---

#### Summary

The goal of this article was to test a clean-room Rust GPU driver under a real model-serving workload, against NVIDIA's own driver on the same card and kernel. The key to the comparison was building both kernel modules against one kernel tree and swapping them in one boot. The results were:

- 🟢 nvdriver matched NVIDIA's driver within 3% per operation and 0.6% per benchmark, with byte-identical output.
- 🟢 Its P2 unlock and memory offset raised generation 1.113x without the drafter and 1.032x with it.
- 🟢 `--backend-sampling` added 1.117x with the drafter, on either driver, with identical output.
- 🟢 All together: 174.2 against 151.3 tokens per second, 1.151x.
- ⚠️ The memory overclock changed every answer at +2500 without any error.
- ⚠️ On this card nvdriver needs NVIDIA's 580 userspace, kept apart from the system's 615.

Scope: one RTX 3050 OEM on a PCIe gen3 x8 link, one i7-5820K host, kernel 7.4.0-rc7, llama.cpp `d1044bc82`, nvdriver `0a5f658`, NVIDIA 615.78.08 and 580.178.04 userspace, on 2026-12-22. Gemma 4 E2B in exact Q4_0 with its exact Q4_0 drafter, one request at a time, six prompts, 256-token replies. The overclock steps ran about 3–5 minutes each, a short stability check; no hour-long run yet. Not yet measured: answer quality on GSM8K and BFCL with `--backend-sampling` (running), whether NVIDIA's driver accepts the same memory offset through NVML, nvdriver's generation trace in the same boot, and offsets combined.

The strategy for testing an independent GPU driver against NVIDIA's own was validated with an incremental step by step approach.

---

#### References

- [nvdriver-rtx3050-gemma4 on GitHub](https://github.com/xbill9/nvdriver-rtx3050-gemma4)
- [nvdriver on GitHub](https://github.com/nvdriver/nvdriver)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [NVIDIA open GPU kernel modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)
- [Exact Q4_0 GGUF of Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 drafter for Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)
- [Nsight Systems](https://developer.nvidia.com/nsight-systems)

Hope you enjoyed it!
