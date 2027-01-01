# nvdriver on an RTX 3050, serving Gemma 4 E2B with llama.cpp

> **Moved.** This rig now lives in [`nvdriver-dev/local-llamacpp-3050oem-2b-q4_0`](https://github.com/xbill9/nvdriver-dev/tree/main/local-llamacpp-3050oem-2b-q4_0), with its history. This repository stays online for the pages that link to it.

nvdriver (`nvidia_rs.ko`, [github.com/nvdriver/nvdriver](https://github.com/nvdriver/nvdriver)) is a clean-room Rust
kernel driver for NVIDIA GPUs. This repository holds every script, raw result and report from testing it against
NVIDIA's own 615.78.08 driver on one RTX 3050 OEM. The workload is Gemma 4 E2B (exact Q4_0 GGUF), served by llama.cpp
with its exact Q4_0 MTP drafter.

**Step by step guide: [ARTICLE-1-HOWTO.md](ARTICLE-1-HOWTO.md)**, published on
[dev.to](https://dev.to/gde/build-a-rust-gpu-driver-and-serve-gemma-4-on-an-rtx-3050-step-by-step-3nbh).

**Benchmarks against NVIDIA's driver: [ARTICLE-2-BENCHMARKS.md](ARTICLE-2-BENCHMARKS.md)**, published on
[dev.to](https://dev.to/gde/a-rust-gpu-driver-against-nvidias-own-gemma-4-on-an-rtx-3050-side-by-side-57lj). Its derived figures come from [`runs/part2-summary/summarize.py`](runs/part2-summary/summarize.py).

| run | question | headline |
| --- | --- | --- |
| [`runs/nvdriver-3050oem`](runs/nvdriver-3050oem/REPORT.md) | nvdriver against stock, separate boots | 110.5 / 152.3 against 110.0 / 151.3 tok/s, 72 of 72 responses identical |
| [`runs/nvdriver-p2-3050oem`](runs/nvdriver-p2-3050oem/REPORT.md) | `disable_cuda_p2=1` | 1.018x without the drafter, P0 at 7000 MHz against P2 at 6800 |
| [`runs/nvdriver-memoc-3050oem`](runs/nvdriver-memoc-3050oem/REPORT.md) | memory clock offset | +2000: 1.086x; clean at +2250, every answer changes at +2500 |
| [`runs/nvdriver-coreoc-3050oem`](runs/nvdriver-coreoc-3050oem/REPORT.md) | core clock offset | +200: prompt 1.06x, generation 1.02x |
| [`runs/deepdive-3050oem`](runs/deepdive-3050oem/REPORT.md) | both drivers in one boot; where a token's time goes; `--backend-sampling` | drivers level within 3% / 0.6%; `--backend-sampling` 1.117x with the drafter; all settings 1.151x stock |
| [`runs/accuracy-bs-3050oem`](runs/accuracy-bs-3050oem) | GSM8K and BFCL with `--backend-sampling`, stock driver | 90.1% and 92.5% with and without it, all answers identical; no speedup on tool calls |
| [`runs/stock-nvml-memoc-3050oem`](runs/stock-nvml-memoc-3050oem) | memory clock offset on the stock driver, through NVML | +2000: 1.089x, identical output |
| [`runs/stock-soak-3050oem`](runs/stock-soak-3050oem) | one hour each at 0, +1000 and +2000, stock driver | 0 of 7,314 responses changed |
| [`runs/soak-3050oem`](runs/soak-3050oem) | one hour at +2000, nvdriver | 1 of 2,496 responses changed |

## Hardware and software

RTX 3050 OEM (GA106, 8 GB, PCIe gen3 x8 link), i7-5820K, Debian sid, kernel 7.4.0-rc7 with Rust, llama.cpp
`7182ef71e`, nvdriver `0a5f658` with NVIDIA 580.178.04 userspace, NVIDIA 615.78.08 open kernel module built against
the same kernel tree.

The llama.cpp commit is the one compiled into the `llama-server` and `llama-bench` binaries, as `bench.json` records it.
The `env.txt` files name `d1044bc82`: that line was read from the source checkout, which was newer than the build.
Every run on both drivers used the same `7182ef71e` binaries.

## Running the scripts

The scripts were run from the rig directory `local-llamacpp-3050oem-2b-q4_0` of a private repository, and read
the model paths and serving flags from that rig's `tpu.env` three directories up (`MODEL_PATH`, `SPEC_DRAFT_MODEL`,
`LLAMA_SERVER_BIN`, `OVERRIDE_TENSORS=per_layer_token_embd\.weight=CUDA0`). Put an equivalent `tpu.env` there to rerun
them. `switch.sh` hard-codes the GPU's PCI address (`0000:01:00.0`) and the build paths used on this machine.

Nsight Systems trace files (`*.nsys-rep`) are not included: they record the profiled process's environment.
