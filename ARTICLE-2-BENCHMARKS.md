---
title: "A Rust GPU Driver Against NVIDIA's Own: Gemma 4 on an RTX 3050, Side by Side"
published: false
description: "nvdriver, a clean-room Rust kernel driver, served Gemma 4 E2B at the same speed as NVIDIA's own driver on an RTX 3050, with identical answers. One llama.cpp flag added 12% on both. A memory clock offset added 3%."
tags: gemma, nvidia, rust, llamacpp
cover_image: https://raw.githubusercontent.com/xbill9/nvdriver-rtx3050-gemma4/main/devto-cover.0ced49be.jpg
series: "Gemma 4 on a Rust GPU Driver"
---

nvdriver (`nvidia_rs.ko`) is a clean-room, open-source Linux kernel driver for NVIDIA GPUs, written in Rust. [Part 1](https://dev.to/gde/build-a-rust-gpu-driver-and-serve-gemma-4-on-an-rtx-3050-step-by-step-3nbh) built it, loaded it on an 8 GB RTX 3050, and served Gemma 4 E2B on it with llama.cpp.

This article provides a step by step comparison with NVIDIA's own driver on the same card: speed, clock settings, where the time goes in each token, and an hour of continuous serving with every answer checked.

https://github.com/xbill9/nvdriver-rtx3050-gemma4

---

#### The Findings

**The two drivers serve Gemma 4 at the same speed.** With the card moved between them in one boot, every serving result was within 0.2%, and all answers were identical.

**One llama.cpp flag is the biggest gain, and it works on both.** `--backend-sampling` picks each token on the GPU. It raised generation from 151.5 to 169.8 tokens per second on NVIDIA's driver, and from 151.7 to 170.0 on nvdriver.

**Both drivers accept a memory clock offset.** With the flag and a +2000 offset, NVIDIA's driver reached 175.0 tokens per second and nvdriver 174.2, about 1.15x NVIDIA's defaults.

**A memory overclock can change answers with no error.** At +2500 on nvdriver, all 24 answers changed while the kernel log stayed clean. At +2000 for an hour, nvdriver changed 1 answer in 2,496 and NVIDIA's driver changed 0 in 2,472.

---

#### What Runs Where?

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 OEM, 8 GB, 120 W, PCIe gen3 x8 |
| CPU and memory | Intel i7-5820K, 46 GiB |
| System | Debian sid, kernel 7.4.0-rc7 |
| NVIDIA's driver | 615.78.08, open kernel module |
| Rust driver | nvdriver `0a5f658` (v0.4.0), with NVIDIA's 580.178.04 libraries and firmware |
| Server | llama.cpp `7182ef71e`, built with CUDA 13.4 |
| Model | Gemma 4 E2B, exact Q4_0, with its drafter guessing 2 tokens ahead |

The speed tests send six prompts (code, chat, story, explanation, facts, summary), one at a time. Replies are 256 tokens at temperature 0, with the prompt cache off. Each prompt runs three times. A speed in this article is the median per prompt, averaged over the six with a geometric mean.

At temperature 0 the same setup should give the same text every time, so every answer is also compared byte for byte.

---

#### At This Point You Should Have…

- nvdriver built and working, from [Part 1](https://dev.to/gde/build-a-rust-gpu-driver-and-serve-gemma-4-on-an-rtx-3050-step-by-step-3nbh)
- NVIDIA's own driver, built for the same kernel
- `llama-server` with CUDA, and the two Gemma 4 files from Part 1
- Root access, and SSH to the machine

---

#### Step 1 — Swap Drivers Without a Reboot

`switch.sh`, in this article's repository, unloads one driver and loads the other:

```bash
sudo bash runs/deepdive-3050oem/switch.sh stock   # NVIDIA 615.78.08
sudo bash runs/deepdive-3050oem/switch.sh rs      # nvdriver
```

The last line it prints names the driver that has the card:

```plaintext
	Kernel driver in use: nvidia_rs
```

The build paths and the GPU's PCI address are set at the top of the script for this machine. Change them for yours.

---

#### Step 2 — Compare the Two Drivers

The order was NVIDIA, nvdriver, NVIDIA, nvdriver, in one boot. The kernel, card, model and `llama-server` binary stayed the same:

| | NVIDIA 615.78.08 | nvdriver | nvdriver / NVIDIA |
| --- | ---: | ---: | ---: |
| serving, no drafter | 110.5 tok/s | 110.6 | 1.000 |
| serving, drafter | 151.5 | 151.7 | 1.001 |
| `llama-bench`, reading a 512-token prompt | 4,233 | 4,225 | 0.998 |
| `llama-bench`, generating 128 tokens | 118.8 | 118.6 | 0.999 |

All answers were identical across the four runs.

Below the model, a small CUDA test timed the operations llama.cpp repeats for every token:

| operation | NVIDIA | nvdriver | nvdriver / NVIDIA |
| --- | ---: | ---: | ---: |
| launch one GPU program and wait | 4.73 µs | 4.84–4.89 µs | 1.029 |
| launch a graph of 1,044 GPU programs | 2.61 µs | 2.50 µs | 0.958 |
| copy 1 MB back to the CPU | 162.8 µs | 162.7–162.8 µs | 1.000 |

The largest gap in that table is 0.16 µs. One generated token takes about 9,000 µs.

---

#### Step 3 — Find Where the Time Goes

An Nsight Systems trace shows when the GPU is working and when it waits. The numbers are nearly the same on both drivers:

| | NVIDIA | nvdriver |
| --- | ---: | ---: |
| no drafter: GPU idle per token | 1.53 ms of 9.87 ms (15%) | 1.47 ms of 9.78 ms (15%) |
| drafter: GPU idle per step | 4.08 ms of 14.91 ms (27%) | 4.01 ms of 14.81 ms (27%) |

With the drafter, the GPU waits for more than a quarter of every step. CPU samples taken in those gaps show the main causes:

| what the CPU was doing | share |
| --- | ---: |
| filling a 262,144-entry table for each token checked | 24.6% |
| sorting part of that table | 10.5% |
| waiting for the GPU and for copies | 26% |
| launching GPU work | 15% |

Gemma 4's vocabulary has 262,144 entries. By default, llama.cpp copies a score for every entry to the CPU and picks the next token there.

---

#### Step 4 — Pick Tokens on the GPU

`--backend-sampling` moves that work to the GPU. llama.cpp labels it experimental. Add it to the `llama-server` command from Part 1:

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/gemma-4-E2B-it-q4_0-exact.gguf \
  --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off \
  -ot 'per_layer_token_embd\.weight=CUDA0' \
  -md ~/models/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf \
  --spec-type draft-mtp -ngld all --spec-draft-n-max 2 \
  --backend-sampling
```

| | without | with | gain |
| --- | ---: | ---: | ---: |
| NVIDIA, no drafter | 110.5 tok/s | 117.8 | 1.066x |
| NVIDIA, drafter | 151.5 | 169.8 | 1.120x |
| nvdriver, no drafter | 110.6 | 118.0 | 1.067x |
| nvdriver, drafter | 151.7 | 170.0 | 1.121x |

The answers were identical with and without the flag.

---

#### Step 5 — Check the Flag on Real Questions

Two standard tests ran with the flag off and on, using NVIDIA's driver and the drafter. GSM8K is 1,319 grade-school math problems. BFCL simple is 400 tool calls.

| | flag off | flag on |
| --- | ---: | ---: |
| GSM8K correct | 1,188 / 1,319 (90.1%) | 1,188 / 1,319 (90.1%) |
| GSM8K generation speed | 195.2 tok/s | 224.0 tok/s |
| BFCL simple correct | 370 of 400 (92.5%) | 370 of 400 (92.5%) |
| BFCL simple generation speed | 209.9 tok/s | 211.3 tok/s |

All 1,319 math answers were the same text with the flag on, generated 1.148x as fast.

---

#### 🔎 Tip: Tool Calls Do Not Get the Speedup

The tool-call test shows almost no gain, and the server log says why. This line appears for all 400 requests:

```plaintext
common_sampler_init: backend sampling is not compatible with grammar, disabling
```

llama.cpp uses a grammar to keep a tool call in the right format, and it returns to picking tokens on the CPU for those requests. An agent that mostly calls tools will see little from this flag. Its plain-text replies still speed up.

---

#### Step 6 — Raise the Memory Clock

Generating a token means reading most of the model from GPU memory, so memory speed matters. Both drivers can raise it.

On nvdriver, it is a file that can be written while the driver runs:

```bash
echo 2000 | sudo tee /sys/module/nvidia_rs/parameters/mem_clk_offset_mhz
```

On NVIDIA's driver, it is a call to the NVML library. `nvml-mem.py` in the repository makes it:

```plaintext
$ sudo python3 runs/stock-nvml-memoc-3050oem/nvml-mem.py set 2000
set 2000 Success
offset 2000 Success
allowed -2000 6000 Success
```

An offset of 2000 raises the reported clock by 1,000 MHz. Results without the drafter and without `--backend-sampling`:

| offset | NVIDIA | gain | nvdriver | gain |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 110.6 tok/s | 1.000x | 112.7 tok/s | 1.000x |
| +1000 | 115.9 | 1.048x | 117.7 | 1.045x |
| +2000 | 120.5 | 1.089x | 122.4 | 1.086x |

All 24 answers at each step matched the ones at offset 0, on both drivers.

---

#### 🔎 Tip: NVIDIA's Driver Lowers the Memory Clock for CUDA

nvdriver starts about 2% ahead in that table because of one setting. During CUDA work, NVIDIA's driver holds the card in a lower power state, P2, with memory at 6,801 MHz. nvdriver can keep it in P0 at 7,000 MHz:

```bash
sudo insmod kernel-open/nvidia_rs.ko runtime_engines=1 'pci_target=*' disable_cuda_p2=1
```

On nvdriver, that setting alone gave 1.018x without the drafter and 1.004x with it.

---

#### Step 7 — Find Where the Overclock Breaks

The offset was raised further on nvdriver, in two more runs that each started again from offset 0:

| offset | memory clock | speed | identical answers |
| ---: | ---: | ---: | ---: |
| +2250 | 8,125 MHz | 123.4 tok/s | 24 of 24 |
| +2500 | 8,250 MHz | 124.4 | **0 of 24** |

At +2500 the server kept running and the kernel log stayed clean. The replies read well. This is the same line at offset 0 and at +2500:

```plaintext
     0: ... it is home to Olympus Mons, the largest volcano and tallest mountain in the solar system.
 +2500: ... it is home to Olympus Mons, the largest volcano in the solar system.
```

Comparing the text with a run at normal clocks is what showed the change. Offsets above +2000 were not tested on NVIDIA's driver.

---

#### Step 8 — Serve for an Hour

Each run below is one hour of requests, with the drafter and `--backend-sampling` on. Every answer was compared with one made at offset 0:

| | memory clock | speed | answers | changed |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA, 0 | 6,801 MHz | 168.7 tok/s | 2,400 | 0 |
| NVIDIA, +1000 | 7,301 MHz | 171.4 | 2,442 | 0 |
| NVIDIA, +2000 | 7,801 MHz | 173.5 | 2,472 | 0 |
| nvdriver, +2000 | 8,000 MHz | 175.0 | 2,496 | **1** |

The card stayed at or below 67 °C, and the kernel log showed no GPU errors in any run.

The changed answer came 7.6 minutes into the nvdriver run, on the planets prompt. The other 2,495 matched. One event is too few to say which part caused it. The same +2000 offset runs the memory about 200 MHz faster on nvdriver, because the card stays in P0. nvdriver was not run for an hour at a lower offset.

---

#### Compare and Contrast

Generation speed with the drafter on:

| setup | tok/s | against NVIDIA's defaults |
| --- | ---: | ---: |
| NVIDIA, defaults | 151.5 | 1.000x |
| nvdriver, defaults | 151.7 | 1.001x |
| NVIDIA + `--backend-sampling` | 169.8 | 1.120x |
| nvdriver + `--backend-sampling` | 170.0 | 1.122x |
| nvdriver + `--backend-sampling`, P0, +2000 | 174.2 | 1.150x |
| NVIDIA + `--backend-sampling`, +2000 | 175.0 | 1.155x |

Without the drafter, the full settings reach 129.6 tokens per second on NVIDIA's driver and 131.2 on nvdriver, from 110.5.

---

#### So, Which One?

For speed, either one. The two drivers are level at defaults and level when tuned.

NVIDIA's driver is the easier choice for a card that has to serve every day. It uses the libraries the system already has, and it ran for an hour at +2000 with every answer unchanged.

nvdriver suits anyone who wants a GPU driver in Rust that they can read, build and change. It runs NVIDIA's own CUDA libraries at full speed, and its clock settings are plain files and module options.

On either driver, start with `--backend-sampling`. It gives about 12% with the drafter and leaves the clocks alone. The memory offset adds about 3% more, and needs its answers checked.

---

#### Summary

The goal of this article was to compare a Rust GPU driver with NVIDIA's own while serving Gemma 4 on an RTX 3050. The key to the solution was moving one card between both drivers in the same boot and comparing every answer byte for byte. The results were:

- 🟢 Both drivers served at the same speed, within 0.2%, with identical answers.
- 🟢 `--backend-sampling` gave 1.12x with the drafter on both drivers.
- 🟢 GSM8K stayed at 90.1% and BFCL simple at 92.5% with the flag on.
- 🟢 NVIDIA's driver ran for an hour at +2000 and all 2,472 answers stayed the same.
- ⚠️ nvdriver changed one answer out of 2,496 in its hour at +2000.
- ⚠️ At +2500 on nvdriver every answer changed, with no error reported.
- ❌ Tool calls get no speedup from `--backend-sampling`.

Scope: one RTX 3050 OEM in one machine, one request at a time, from 2026-12-22 to 2026-12-28. The driver comparison in Steps 2 and 4 is from one boot. The clock, accuracy and one-hour runs are from separate boots, and NVIDIA's ran on a build of the same kernel source without the nova driver. GSM8K and BFCL ran on NVIDIA's driver only. Long prompts and several requests at once were not tested.

The strategy for comparing an independent GPU driver with NVIDIA's own was validated with an incremental step by step approach.

---

#### References

- [Part 1: Build a Rust GPU Driver and Serve Gemma 4 on an RTX 3050](https://dev.to/gde/build-a-rust-gpu-driver-and-serve-gemma-4-on-an-rtx-3050-step-by-step-3nbh)
- [nvdriver-rtx3050-gemma4 on GitHub](https://github.com/xbill9/nvdriver-rtx3050-gemma4)
- [nvdriver on GitHub](https://github.com/nvdriver/nvdriver)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Exact Q4_0 GGUF of Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 drafter for Gemma 4 E2B](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)
- [Nsight Systems](https://developer.nvidia.com/nsight-systems)
