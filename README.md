<p align="center">
  <img src="assets/hero.png" alt="qwen4-cpu: Run Alibaba Qwen4-35B-A3B (56.4B MoE) at 13 to 85 tok/s on pure CPU (PC, Mac, or €8.49 to €110/mo VPS, zero GPU) using 9 C++/SIMD patches to ik_llama.cpp and GSQ3-HCQ5-F32R quantization" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-34d399?style=flat-square&labelColor=0b0f17" alt="License: MIT"></a>
  <a href="#benchmarks-100-direct-hardware-measurements"><img src="https://img.shields.io/badge/Hardware-CPU%20Only%20(0%20GPU)-38bdf8?style=flat-square&labelColor=0b0f17" alt="CPU Only: 0 GPU"></a>
  <a href="https://huggingface.co/alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF"><img src="https://img.shields.io/badge/Hugging%20Face-Pre--Converted%20GGUF-fbbf24?style=flat-square&labelColor=0b0f17" alt="Hugging Face Pre-Converted GGUF"></a>
  <a href="#10-task-executable-coding-eval-live-on-2949mo-cx53"><img src="https://img.shields.io/badge/Live%20Code%20Eval-10%2F10%20Pass%402-10b981?style=flat-square&labelColor=0b0f17" alt="Live Coding Eval: 10/10 Pass@2"></a>
  <a href="#quick-start-zero-compile-on-linux--windows"><img src="https://img.shields.io/badge/RAM-8%20GB%20Low--RAM%20%7C%2014%20GB%20Full-a78bfa?style=flat-square&labelColor=0b0f17" alt="RAM: 8 GB Low-RAM or 14 GB Full"></a>
</p>

<p align="center">
  <a href="#live-1x-demo-0-gpu-hetzner-cpx42"><b>Live Demo</b></a> &nbsp;&middot;&nbsp;
  <a href="#quick-start-zero-compile-on-linux--windows"><b>Quick Start</b></a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works-gpu-vs-cpu-vs-ram-vs-ssd">How It Works</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks-100-direct-hardware-measurements"><b>Benchmarks</b></a> &nbsp;&middot;&nbsp;
  <a href="#cheapest-pure-cpu-vps-picks">Cheapest VPSs</a> &nbsp;&middot;&nbsp;
  <a href="#10-task-executable-coding-eval-live-on-2949mo-cx53">10-Task Eval</a> &nbsp;&middot;&nbsp;
  <a href="#honest-trade-offs-vs-stock-bf16">Trade-Offs</a> &nbsp;&middot;&nbsp;
  <a href="#architecture--the-15-csimd-patches">Architecture</a>
</p>

---

# qwen4-cpu: Run Qwen4-35B-A3B on Pure CPU (PC, Mac & VPS, Zero GPU)

Run Alibaba's 56.4B-parameter `Qwen4-35B-A3B` at **13 to 85 tok/s** on ordinary CPUs with **zero GPU**, on a desktop, laptop, or €8.49/mo VPS.

- **Half the RAM (or a quarter):** `14.0 GiB` active RAM (`7.6 GiB` in `--low-ram` mode vs `29.3 GiB` stock `Q4_K_M`), with the `20.3 GiB` sparse n-gram table streamed from NVMe.
- **Real coding speed:** **13.2 tok/s** on an 8 GB €8.49/mo VPS (`2.3x` faster than stock 4-core `Q4_K_M` in `1/4` the RAM), **35.3 to 45.6 tok/s** (**71.5** refactor, **10/10 Pass@2** executed code eval) on €29.49/mo 32 GB, up to **84.6 tok/s** on DDR5 AVX-512.
- **Zero-friction setup:** Prebuilt `AVX2`/`AVX2+VNNI`/`AVX-512` binaries (`v1.2.0`) for Linux `x86_64` and standalone 0-DLL Windows `.exe`, auto-build on macOS Apple Silicon, pre-converted weights on Hugging Face, built-in Web Chat with zero-key local web search, and an OpenAI `/v1` API.

## Live 1x Demo (0% GPU, Hetzner `cpx42`)

<p align="center">
  <img src="assets/demo-1x.webp" alt="Unaccelerated 1x real-time lossless demo of qwen4-cpu running Qwen4-35B-A3B on a Hetzner cpx42 (8 vCPU AMD EPYC Genoa DDR5 AVX-512, 16 GB RAM, 0% GPU) at 47.3 tok/s streaming TypeScript code" width="100%">
</p>

*Unaccelerated **1x real-time** capture on **Hetzner `cpx42`** (€58.99/mo `hel1` / €69.49/mo `nbg1` net, 8 vCPU EPYC-Genoa DDR5 AVX-512, 16 GB RAM, **0% GPU**, 0 swap): **47.3 tok/s** sustained across 905 tokens (**51.9 tok/s** peak, **0.49s** TTFT, `13.6 GiB` RSS), deployed via `install.sh` with zero compile.*

---

## Quick Start (Zero Compile on Linux & Windows)

> **Requirements:** `16 GB` RAM (or `8 GB` with `--low-ram`), `~35 GB` free SSD (`33.5 GiB` one-time download from Hugging Face: `~90s` on a fast VPS, a few minutes on home broadband), `0` GPU.

### 1. Local PC, Mac & Windows (Native, Zero Docker Required)

**Linux `x86_64`, WSL2 & macOS Apple Silicon:**

```bash
curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash
# Optional Swift-Qwen4 variant (2.28x faster coding wall-clock, -57% tokens, same 14 GiB RAM):
curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash -s -- --variant swift
```

**Windows 10/11 `x86_64` (PowerShell, standalone 0-DLL `.exe`):**

```powershell
irm https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.ps1 | iex
# Optional Swift-Qwen4 variant:
# $env:QWEN4_VARIANT="swift"; irm https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.ps1 | iex
```

Auto-detects RAM (`8 GB` / `16 GB` / `24 GB` / `32 GB+`), CPU ISA (`AVX-512`, `AVX2+VNNI`, `AVX2`, or Apple Silicon NEON), and Intel hybrid P-cores, fetches the SHA-256 verified engine ([GitHub Releases `v1.2.0`](https://github.com/alexfrih/qwen4-cpu/releases/tag/v1.2.0)) + pre-converted weights ([`alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF`](https://huggingface.co/alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF)), and opens Web Chat + OpenAI `/v1` API on `http://127.0.0.1:8080`.
*(Linux `x86_64` and Windows `x86_64`: 0s compile, zero external DLLs or Python pre-install needed. macOS Apple Silicon: run `brew install cmake` once for an automatic ~2m native build with macOS `-dple`/`-dexp` NVMe offloading enabled.)*

**Once installed (relaunch anytime, check hardware, or call the API):**

```bash
# Relaunch Web Chat + API after closing your terminal
qwen4 start --open

# Inspect CPU (AVX2 / AVX-512 / P-cores), RAM, SSD, and recommended preset
qwen4 doctor

# Call the OpenAI-compatible /v1 API directly
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python binary search."}]}'
```

### 2. Docker (Linux `x86_64` & Windows Docker Desktop)

```bash
docker run -it --rm -p 127.0.0.1:8080:8080 -v qwen4-data:/data ghcr.io/alexfrih/qwen4-cpu:latest
```

Bundles portable `AVX2`, `AVX2+VNNI`, and `AVX-512` engines (auto-selected at runtime), respects cgroup RAM limits, supports offline restarts once `/data` is cached, and accepts `-e VARIANT=swift`, `-e API_KEY=...`, `-e PARALLEL=4`, `-e CODE_VOCAB=1`, `-e SPEC_AUTOTUNE=1`, `-e LOW_RAM=1`, `-e FULL_VOCAB=1`, `-e CTX=16384`, `-e REASONING=off`.

### 3. Remote Linux VPS (`systemd` or Zero-SSH `cloud-init`)

```bash
KEY="sk-$(openssl rand -hex 24)" && echo "API key: $KEY"
curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | sudo bash -s -- --system --port 8080 --api-key "$KEY"
```

Or paste [cloud-init.yml](cloud-init.yml) into **Cloud config / User data** when booting any Ubuntu 24.04 or 26.04 VPS (Hetzner, OVHcloud, Contabo, Netcup, DigitalOcean, HostHatch, Vultr; glibc >= 2.35): generates a random Bearer key in `/root/qwen4-api-key.txt` (`chmod 600`) and serves `:8080` automatically. Ubuntu 26.04 is the current VPS image that satisfies the prebuilt glibc requirement without fighting apt-managed Python packages.

### Platform Support

| Platform | Method | Compile? | Runtime | Notes |
|---|---|---:|---|---|
| **Linux `x86_64`** (PC, server, VPS) | `curl \| bash` or Docker | **No (0s)** | Native `x86_64` | Prebuilt `AVX2` + `AVX2+VNNI` + `AVX-512` (`glibc >= 2.35`), 2 MiB HugePages, Intel P-core auto-pinning |
| **Windows 10/11 `x86_64`** | `irm ... \| iex`, Docker, or WSL2 | **No (0s)** | Native `.exe` (0 DLLs) | Standalone UCRT `.exe` (`avx2`, `avx2-vnni`, `avx512`; no Visual C++ Redistributable, auto-bundles Python 3.12 if missing); Docker & WSL2 also verified under strict `7.8 GB` / `15 GB` caps |
| **macOS Apple Silicon** (M1-M6) | `curl \| bash` (`brew install cmake`) | ~2m auto | Native ARM64 CPU | Pure CPU NEON (`-DGGML_METAL=OFF`) + patched macOS `-dple`/`-dexp` NVMe offload (**`47.8–61.0 tok/s`** measured on M6); auto Low-RAM on <=16 GB Macs |
| **Linux ARM64** (Ampere, Graviton, CAX) | `scripts/deploy_vps.sh` | ~60s source | Native ARM64 CPU | Source build (`v1.2.0` prebuilt binaries target `x86_64`) |

All install paths include the zero-dependency **Web Chat** ([webui/server.py](webui/server.py)) with live `tok/s` / TTFT / cold-vs-warm prefix-cache telemetry, live RAM loading progress, and **zero-key local web search** ([webui/search.py](webui/search.py): Wikipedia, Hacker News, GitHub, StackOverflow, Google News RSS, MDN, Hugging Face, arXiv, plus optional `SEARXNG_URL` / `BRAVE_API_KEY` / `TAVILY_API_KEY`).

<details>
<summary>Preview: Built-In Web Chat with live local Web Search cards &amp; Playwright test suite</summary>

<p align="center">
  <img src="assets/webui-preview.png" alt="qwen4-cpu built-in web chat showing live tok/s telemetry, collapsible reasoning, and 6 verified local web search source cards with inline citations" width="100%">
</p>

Run the 6-journey end-to-end Playwright suite (offline onboarding, live loading bar, streaming `tok/s`, live web search, 401 recovery, mobile layout):
```bash
bun tests/synthetic_user_test.mjs
```
</details>

<details>
<summary>Advanced: local CLI (<code>./qwen4</code>), from-source build (<code>scripts/deploy_vps.sh</code>) &amp; OpenCode v2.5+ config</summary>

```bash
git clone https://github.com/alexfrih/qwen4-cpu.git && cd qwen4-cpu

# Start on an existing local GGUF in 100% pure CPU mode + open Web Chat:
./qwen4 start --model /path/to/Qwen4-00001-of-00002.gguf --open

# Coding-agent / tool API (no thinking tokens, 256k ctx on 32 GB):
./qwen4 start --model /path/to/Qwen4-00001-of-00002.gguf --ctx 262144 --no-reasoning

# Multi-user batched decode (4 concurrent streams x 8k ctx/slot = 32k total, omits spec automatically, -520 MiB RSS):
./qwen4 start --parallel 4 --ctx 8192

# Compact 96k English/code/FR target head (~108 MiB vs 156 MiB Latin-Pure) or 12k+ long-context autotune:
./qwen4 start --code-vocab --spec-autotune

# Full from-source native LTO build + GSQ3-HCQ5-F32R conversion + systemd deploy:
sudo bash scripts/deploy_vps.sh --profile gsq3-hcq5 --port 8080 --api-key "sk-$(openssl rand -hex 24)"
# Optional flags: --variant swift, --profile quasar2s (QUASAR-QAT IQ2_S + 11.5 GB IQ4_NL n-gram, -10.9 GiB disk & +19-33% faster), --profile gsq3-hcq5-q8r (-67 MiB/tok Q8_0 routers), --parallel 4, --code-vocab, --spec-autotune, --draft-model PATH, --full-vocab, --low-ram, --no-reasoning, --ctx 8192 --cache-ram 128 (16 GB VPS), --ctx 262144 --cache-ram 4096 --no-reasoning (32 GB agents)
```

**Lean OpenCode v2.5+ config (~2k base context instead of 13k default; matches `--ctx 262144 --no-reasoning`, use `"reasoning": true` and `"context": 32768` on default installs):**

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "default_agent": "fast",
  "model": "qwen4-vps/qwen4-35b-a3b",
  "agent": {
    "fast": {
      "mode": "primary",
      "prompt": "You are a concise, senior software engineer in a terminal coding CLI. Use bash/read/edit/write/grep/glob and verify changes with real commands.",
      "permission": { "*": "deny", "bash": "allow", "read": "allow", "edit": "allow", "write": "allow", "grep": "allow", "glob": "allow" }
    }
  },
  "provider": {
    "qwen4-vps": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://<your-vps-ip>:8080/v1", "apiKey": "<your-api-key>" },
      "models": { "qwen4-35b-a3b": { "tool_call": true, "reasoning": false, "limit": { "context": 262144, "output": 8192 } } }
    }
  }
}
```
</details>

---

## How It Works: GPU vs CPU vs RAM vs SSD

<p align="center">
  <img src="assets/how-it-works.png" alt="Hardware component comparison showing stock Qwen4 needing a GPU or 29.3 GiB RAM versus qwen4-cpu running 100% on CPU in 14.0 GiB RAM (or 7.6 GiB Low-RAM) with the 20.3 GiB sparse n-gram table on NVMe SSD" width="100%">
</p>

---

## Benchmarks (100% Direct Hardware Measurements)

<p align="center">
  <img src="assets/benchmarks.png" alt="Direct pure-CPU Qwen4-35B-A3B throughput measurements from 5.7 tok/s stock Q4_K_M to 13.2 tok/s on 8 GB cx33, 20.3 tok/s on desktop i9-12900K, 29.9 tok/s on cx43, 45.6 tok/s pure code and 71.5 tok/s refactor on cx53, and 84.6 tok/s on EPYC Genoa DDR5" width="100%">
</p>

### Apples-to-Apples Software Gain (Same Core Count, 0 GPU)

| Identical Hardware Class | Stock `Q4_K_M` (`llama.cpp`) | `qwen4-cpu` (`GSQ3-HCQ5-F32R`) | Same-Hardware Gain |
|---|---:|---:|---:|
| **4 vCPU AVX2 VPS** | `5.7 tok/s` (`29.3 GiB` RAM, needs 32 GB+ VPS) | **`13.2 tok/s`** (`7.6 GiB` cgroup, 0 swap, €8.49/mo) | **`2.3x`** faster in **`1/4`** the RAM |
| **Desktop i9-12900K** (8 P-cores, AVX2, NVMe) | `~5 tok/s` (`~31 GiB` RAM) | **`14.2 – 20.3 tok/s`** (`14.0 GiB` RSS, `9 s` cold boot) | **`~3x – 4x`** faster, **`-55%`** RAM |

### Direct Pure-CPU Hardware Measurements (Zero Extrapolations)

Every figure below was directly measured on live hardware (raw JSON: [benchmarks/results/throughput_summary.json](benchmarks/results/throughput_summary.json)):

| Measured Machine (0 GPU) | Price / mo HT | Variant | Live RSS | Chat / Mixed | Pure Code | Multi-Turn Refactor (`suffix+MTP`) |
|---|---:|---|---:|---:|---:|---:|
| Baseline (4c AVX2, stock) | ~€10 | Stock `Q4_K_M` | 29.3 GiB | 5.7 tok/s | - | - |
| **Hetzner `cx33`** (4c EPYC-Rome, **8 GB**, `--low-ram`) | **€8.49** | `GSQ3-HCQ5-F32R` (mmap) | **7.6 GiB cap** | 7.5 (cold) | **13.2 tok/s** *(cgroup)* | - |
| **Windows Server 2025** (4c/8t Xeon 8370C, native `.exe`) | Native Win | `GSQ3-HCQ5-F32R` | 14.5 GiB | **12.2 tok/s** | **15.3 tok/s** | **16.1 tok/s** |
| **Desktop Intel i9-12900K** (8 P-cores, AVX2, NVMe) | Local PC | `GSQ3-HCQ5-F32R` | 14.0 GiB | **14.2 tok/s** | **16.5 – 20.3 tok/s** | **18.1 tok/s** |
| **MacBook Air Apple M5** (10c NEON, 24 GB, loaded) | Local Mac | `GSQ3-HCQ5-F32R` | 14.5 GiB | **18.4 tok/s** | **16.4 – 20.3 tok/s** | **16.8 tok/s** |
| **Hetzner `cx43`** (8c EPYC-Rome, 16 GB) | **€15.99** | `GSQ3-HCQ5-F32R` | 13.7 GiB | **25.2 tok/s** | **29.9 tok/s** | - |
| **Hetzner `cx53`** (16c EPYC-Rome, 32 GB) | **€29.49** | `GSQ3-HCQ5-F32R` | 14.0 GiB | **31.0 – 36.7 tok/s** | **42.4 – 45.6 tok/s** | **71.5 tok/s** |
| **Hetzner `cpx42`** (8c EPYC-Genoa DDR5 AVX-512, 16 GB) | **€69.49** | `GSQ3-HCQ5-F32R` | 13.6 GiB | **40.5 tok/s** *(live)* | **47.3 tok/s** (`51.9` peak) | - |
| **Mac Mini Apple M6** (12c NEON, 32 GB, **0% GPU**) | Local Mac | `GSQ3-HCQ5-F32R` | 14.5 GiB | **47.8 tok/s** | **51.9 tok/s** (`41.5` low-ram) | **54.2 – 61.0 tok/s** |
| **Hetzner `cpx62`** (16c EPYC-Genoa DDR5, 32 GB) | **€110.49** | `GSQ3-ActiveSlim-Pro` | 13.7 GiB | **54.4 tok/s** | **77.7 tok/s** | **62.6 – 69.6 tok/s** |
| **Hetzner `cpx62`** (16c EPYC-Genoa DDR5, 32 GB) | **€110.49** | `GSQ2-ActiveSlim-Pro` | 11.6 GiB | **58.8 – 68.0 tok/s** | **81.8 tok/s** | **82.6 – 84.6 tok/s** |

*Note: `cx33` measured inside a strict `MemoryMax=7600M` `MemorySwapMax=0` Linux cgroup (`-t 4`). `cpx42` measured live with the prebuilt `v1.0.0` `AVX-512` binary during the 1x Web Chat recording above (`13.6 GiB` RSS, `0 B` swap, `0.49s` TTFT, `-c 8192 -b 512 -ub 512`). Apple M6 measured at `-t 10` (`-t 8` hit `61.0 tok/s` refactor, `3.96s` cold boot, `0.61s` boot / `41.5 tok/s` in `--low-ram`); Apple M5 measured on a busy 24 GB laptop with ~15 GB background desktop apps open.*

### Optional Variant: `Swift-Qwen4-35B-A3B` (`--variant swift`, 2.28x Faster Coding Wall-Clock)

[`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (Apache 2.0) keeps the exact Qwen4-35B-A3B architecture and the byte-identical 20.5B n-gram shard (`sha256: 537fac73...`), so `qwen4-cpu` converts and serves it with the same `GSQ3-HCQ5-F32R` pipeline while cutting verbose thinking tokens by over half. Directly measured apples-to-apples on local **Intel Core i9-12900K** (8 P-cores pinned, 0% GPU; raw JSON: [benchmarks/results/swift_vs_base_i9_12900k.json](benchmarks/results/swift_vs_base_i9_12900k.json)):

| Identical Pure-CPU Benchmark (`i9-12900K`, 0% GPU) | Base `Qwen4-GSQ3-HCQ5-F32R` | **`Swift-Qwen4-GSQ3-HCQ5-F32R`** | Measured Gain |
|---|---:|---:|---:|
| 3-Task Coding Suite (`algo_dp`, `csv_rfc4180`, `ts_lru`) | `128.7 s` (`2,898 tok`, `23.7 tok/s`) | **`56.5 s`** (**`1,243 tok`**, `23.7 tok/s`) | **`2.28x` faster** (**`-57.1%`** tokens) |
| 8-Task Voice & Tool-Calling Suite (FR) | `8/8` (`852 tok`, `23.6 tok/s`) | **`8/8`** (`808 tok`, `20.9 tok/s`) | `100%` tool parity, `-5.2%` tokens |

Zero-compile 1-click install (pulls pre-converted `Swift-Qwen4-GSQ3-HCQ5-F32R-00001-of-00002.gguf` from [`alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF`](https://huggingface.co/alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF) and reuses shard 2 without re-downloading 20.3 GiB if already present):

```bash
# Linux / macOS / WSL2:
curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash -s -- --variant swift
# Docker:
docker run -it --rm -p 127.0.0.1:8080:8080 -e VARIANT=swift -v qwen4-data:/data ghcr.io/alexfrih/qwen4-cpu:latest
# Relaunch anytime:
qwen4 start --variant swift --open
```

Or build from source directly from [`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) via `sudo bash scripts/deploy_vps.sh --variant swift --profile gsq3-hcq5`.

### Multi-User Batching, Long Context & Prefill Measurements (`i9-12900K`, 0% GPU)

Directly measured on local **Intel Core i9-12900K** (8 P-cores pinned, `38.6 GB/s` sustained DRAM read ceiling, `~1.55 GiB/tok` active traffic; raw JSON: [benchmarks/results/cpu_optimizations_i9_12900k.json](benchmarks/results/cpu_optimizations_i9_12900k.json)):

| Mode / Optimization | Baseline | Measured Result | Notes |
|---|---:|---:|---|
| **Patch 11 (`iqk_fused_delta_net_rows`, AVX2 prefill)** | `114.4` (`llama-server` 3.3k) / `130.8` (`llama-cli` 3.5k) | **`129.8`** (**`+13.5%`**) / **`145.6 tok/s`** (**`+11.3%`**) | Numerically equivalent register-tiled AVX2+FMA DeltaNet prefill |
| **Multi-user batching (`--parallel 4`, 4 concurrent streams)** | `26.92 tok/s` agg (`-np 1` spec, `28.53s` wall) | **`31.13 tok/s` agg** (**`+15.6%`**, `24.67s`, `10.0–10.2/user`) | Auto-omits `--spec-type` (`-520 MiB` RSS, zero queue wait) |
| **Long-context 13.3k decode (`--spec-autotune`, `-c 24576`)** | `18.40 tok/s` (`suffix:8 + mtp:4`, `13.90 GiB`) | **`19.80 tok/s`** (**`+7.6%`**, `13.66 GiB`) | Single-stage MTP dynamic autotuner cuts wasted drafts |
| **Footprint opt-ins (`gsq3-hcq5-q8r` + `--code-vocab` 96k)** | `18.70 tok/s` raw 1-tok (`F32R` + `142k`) | **`19.48` (`Q8R`) -> `20.03 tok/s`** (`Q8R+96k`, **`+7.1%`**) | `-67 MiB/tok` (`Q8_0` routers) + `-48 MiB/tok` (`96k` ASCII head) |
| **Patched DFlash2 (`--draft-model`, Patch 10a+10b `p_min=0.35`)** | `14.54 / 17.38 / 20.60` (`p_min=0`) | **`17.18 / 18.45 / 25.25 tok/s`** (**`+6.2%` to `+22.6%`**) | Opt-in only (`+18.2%` chat, `+6.2%` code, `+22.6%` refactor): default `suffix:8+MTP` (`22.3 / 25.1 / 30.3`) stays faster on CPU |

### `v1.2.0` Engine, Router Norm & `QUASAR-QAT` Measurements (`i9-12900K`, 0% GPU)

Directly measured on **Intel Core i9-12900K** (8 P-cores pinned, portable Ubuntu 22.04 `glibc <= 2.35` static-C++ binaries, `0%` GPU; raw JSON: [benchmarks/results/v120_benchmarks_i9_12900k.json](benchmarks/results/v120_benchmarks_i9_12900k.json)):

| `v1.2.0` Upgrade | Baseline | Measured Result | Notes |
|---|---:|---:|---|
| **Prebuilt `avx2-vnni` vs portable `avx2`** | `76.2 / 71.4` pp (`2.3k / 5.4k`), `17.8 / 20.7` short chat/code tg | **`108.5 / 110.0` pp** (**`+42.4% / +54.1%`**), **`19.8 / 21.9` tg** (**`+11.2% / +5.8%`**) | Auto-selected on Intel 12th–14th Gen / Core Ultra (`vpdpbusd`); identical `13.57 GiB` RSS on 16 GB preset (`5.4k` decode stays DRAM-bound: `18.8 -> 17.4 tok/s`) |
| **Patch 2A/2B: *Watch Your Norms* Token-α (`arXiv:2612.13386`)** | `2/6` Pass@1 (`>600s` wall), `41.7%` MTP acc | **`4/6` Pass@1 (`283s`, `2.1x` wall)**, **`46.4%` MTP acc** (**`+4.7 pp`**) | Divides surviving `-ser` / `QWEN4_MTP_K` weights by original top-8 sum (zero extra sort) |
| **Patch 15: `tools` + `response_format: json_schema`** | `0` tool calls (both JSON agent tasks failed, `11/13`) | **Both pass with tool calls** (**`12/13`**, **`6/6` hard** incl. 74k-tok multihop) | Allows tool calls OR schema-conformant JSON instead of banning `<tool_call>` |
| **Opt-in `--profile quasar2s` (`QUASAR-QAT IQ2_S` + `IQ4_NL` n-gram)** | `33.43 GiB` disk, `28.1 tok/s` (`5/10` Pass@1 Swift) | **`22.52 GiB` (`-10.9 GiB`)**, **`33.4 tok/s`** (**`+18.9%`**, **`7/10` Pass@1**), **`25.7–29.2`** single-prompt (**`+30–33%`**) | `-1.08 GiB` RSS, `653` repacked `_R4`/`_R8` tensors, `7/7` std agent tasks |

---

## Cheapest Pure-CPU VPS Picks

`qwen4-cpu` runs on **any `x86_64` Linux VPS with >= 8 GB RAM and >= 50 GB NVMe** (no vendor lock-in). Six standout picks by budget tier (estimates explicitly marked):

| Pick | Provider & Plan | Price / mo | Specs | Regions | Throughput |
|---|---|---:|---|---|---|
| **Cheapest global (8 GB)** | **Contabo `Cloud VPS 10`** | **~€5.50** | 4c EPYC · 8 GB · 75 GB NVMe | EU / US / Asia | *~10–14 tok/s (est., `--low-ram`)* |
| **Cheapest measured (8 GB)** | **Hetzner `cx33`** | **€8.49** | 4c EPYC-Rome · 8 GB · 80 GB NVMe | EU | **13.2 tok/s** *(measured, `--low-ram`, 0 swap)* |
| **Cheapest 16 GB DDR5** | **ComputeBox `Turin 16GB`** | **€8.50** | 4c EPYC 9655 Zen 5 · 16 GB DDR5 | EU (DE) | *~25–42 tok/s (est., full in RAM)* |
| **Best 16 GB hourly** | **Hetzner `cx43`** | **€15.99** | 8c EPYC-Rome · 16 GB · 160 GB NVMe | EU | **25.2–29.9 tok/s** *(measured)* |
| **Best daily driver (32 GB)** | **Hetzner `cx53`** | **€29.49** | 16c EPYC-Rome · 32 GB · 320 GB NVMe | EU | **35.3–45.6 tok/s** (**71.5** refac, *measured*) |
| **Best dedicated DDR5** | **Netcup `RS 2000 G12.5`** | **€34.20*** | 8 **dedicated** EPYC 9645 Zen 5 · 16 GB DDR5 | EU / US | *~41–75 tok/s (est., 0 CPU steal; 12-mo term)* |

<details>
<summary>Full 9-provider price directory (OVHcloud, AlphaVPS, HostHatch, Hostinger, IONOS, Contabo, Netcup, ComputeBox, Hetzner)</summary>

*Late-2026 baseline net pricing; `*` indicates 12/24-month commitment or intro promo. Throughput in italics is estimated from EPYC-Rome and EPYC-Genoa measurements.*

| Provider & Plan | Price / mo | Specs (CPU / RAM / NVMe) | Regions | Preset | Speed & Notes |
|---|---:|---|---|---|---|
| **Contabo `Cloud VPS 10`** | **~€5.50** | 4c EPYC · 8 GB · 75 GB NVMe | EU / US / Asia | `--low-ram` | *~10–14 tok/s* |
| **OVHcloud `VPS-2`** | **€7.21** | 4c · 8 GB · 75 GB NVMe | EU / US / CA / APAC | `--low-ram` | *~10–14 tok/s* · unlimited traffic |
| **Contabo `Cloud VPS 20`** | **~€7.50** | 6c EPYC · 12 GB · 100 GB NVMe | EU / US / Asia | `--low-ram` | *~15–22 tok/s* |
| **Hetzner `cx33`** | **€8.49** | 4c EPYC-Rome · 8 GB · 80 GB NVMe | EU | `--low-ram` | **13.2 tok/s** *(measured, 0 swap)* |
| **ComputeBox `Turin 16GB`** | **€8.50** | 4c EPYC 9655 Zen 5 · 16 GB DDR5 · 150 GB | EU (DE) | `--ctx 8192` | *~25–42 tok/s* *(promo batch)* |
| **AlphaVPS `HP 16GB`** | **€10.19** | Xeon Scalable / EPYC · 16 GB · NVMe | EU / US | `--ctx 8192` | *~18–28 tok/s* |
| **OVHcloud `VPS-3`** | **€10.40** | 6c · 12 GB · 100 GB NVMe | EU / US / CA / APAC | `--low-ram` | *~15–22 tok/s* · unlimited traffic |
| **Hostinger `KVM 4`** | **~$12.99*** | 4c EPYC · 16 GB · 200 GB NVMe | Global | `--ctx 8192` | *~16–22 tok/s* *(24-mo promo)* |
| **Contabo `Cloud VPS 30`** | **~€14.00** | 8c EPYC · 24 GB · 200 GB NVMe | EU / US / Asia | default (`32k`) | *~20–30 tok/s* |
| **IONOS `VPS XL`** | **~$14.00*** | 8c · 16 GB · 480 GB NVMe | EU / US | `--ctx 8192` | *~22–30 tok/s* *(12-mo intro)* |
| **HostHatch `NVMe 16GB`** | **$15.00** | 4c EPYC Milan (2 ded.) · 16 GB · 75 GB | US / EU / Asia | `--ctx 8192` | *~18–26 tok/s* |
| **Hetzner `cx43`** | **€15.99** | 8c EPYC-Rome · 16 GB · 160 GB NVMe | EU | `--ctx 8192` | **25.2–29.9 tok/s** *(measured)* |
| **AlphaVPS `32GB`** | **€19.54–€22.99** | Multi-vCPU · 32 GB · NVMe | EU / US | default (`32k`) | *~25–40 tok/s* |
| **OVHcloud `VPS-4`** | **€19.96** | 8c · 24 GB · 200 GB NVMe | EU / US / CA | default (`32k`) | *~24–32 tok/s* · unlimited traffic |
| **Netcup `VPS 2000 G12.5`** | **€22.62*** | 8c EPYC 9645 Zen 5 · 16 GB DDR5 · 256 GB | EU / US | `--ctx 8192` | *~35–62 tok/s* *(12-mo; €19.23 24-mo)* |
| **HostHatch `NVMe 32GB`** | **$29.00** | 8c EPYC Milan (3 ded.) · 32 GB · 125 GB | US / EU / Asia | default (`32k`) | *~28–42 tok/s* |
| **Hetzner `cx53`** | **€29.49** | 16c EPYC-Rome · 32 GB · 320 GB NVMe | EU | default (`32k`) | **35.3–45.6 tok/s** (**71.5** refac, *measured*) |
| **Netcup `RS 2000 G12.5`** | **€34.20*** | 8 dedicated EPYC 9645 · 16 GB DDR5 · 256 GB | EU / US | `--ctx 8192` | *~41–75 tok/s* *(12-mo; €29.07 24-mo)* |
| **Netcup `VPS 4000 G12.5`** | **€38.11*** | 12c EPYC 9645 · 32 GB DDR5 · 512 GB | EU / US | default (`32k`) | *~45–75+ tok/s* *(12-mo; €32.40 24-mo)* |
</details>

---

## 10-Task Executable Coding Eval (Live on €29.49/mo `cx53`)

Executed end-to-end against `http://<cx53>:8080/v1/chat/completions` (`GSQ3-HCQ5-F32R`, `LatinPure 142k` + `16k` draft shortlist, `-ser 4,0.40`, `suffix:8 + mtp:4 p_min=0.50`, `--reasoning-effort low --reasoning-budget 768`) using [benchmarks/code_eval.py](benchmarks/code_eval.py) with hidden unit tests in Python 3, Node.js, SQLite 3, and Bash ([raw results](benchmarks/results/live_code_eval_cx53.json)):

- **Pass@1 (1-shot):** **5 / 10 (50%)** &nbsp;|&nbsp; **Pass@2 (1 automated stack-trace retry):** **10 / 10 (100%)** &nbsp;|&nbsp; **Live avg speed:** **`35.3 tok/s`** (`14.02 GiB` RSS)

| # | Executable Task | Language | Result | Live Speed |
|---:|---|---|---|---:|
| 1 | Weighted Interval DP `O(n log n)` (`n = 50,000` perf check) | Python | **PASS@2** | 33.2 tok/s |
| 2 | Multi-bug HTTP Router repair (precedence, `%2F`, trailing `/`) | Python | **PASS@1** | 32.4 tok/s |
| 3 | Asyncio Singleflight LRU Cache (30 concurrent callers, non-blocking) | Python | **PASS@2** | **37.8 tok/s** |
| 4 | Priority Concurrency Pool + `AbortSignal` | Node.js | **PASS@2** | 34.2 tok/s |
| 5 | Recursive-Descent Math Parser (`2^3^2`, `-2^2`, vars, errors) | Node.js | **PASS@2** | 31.6 tok/s |
| 6 | RFC-4180 Streaming CSV Parser (escaped `""`, embedded newlines) | Python | **PASS@1** | 33.4 tok/s |
| 7 | Window-Function Gaps-and-Islands Sessionization (`1800s` boundary) | SQLite | **PASS@1** | 30.2 tok/s |
| 8 | Grid Shortest Path with `k` wall-breaks (`40x40` pruning) | Python | **PASS@1** | **35.7 tok/s** |
| 9 | Safe Recursive Log Analyzer (spaces in paths, case-sensitive) | Bash | **PASS@2** | 31.9 tok/s |
| 10 | Double-Entry Decimal Invoice Split (negative credit notes) | Python | **PASS@1** | **37.9 tok/s** |

Reproduce on your own instance:

```bash
python3 benchmarks/code_eval.py --url http://127.0.0.1:8080/v1/chat/completions --api-key "<your-api-key>"
```

---

## Honest Trade-Offs vs Stock BF16

**100% mathematically lossless (zero quality loss):**
- All C++/SIMD/LTO engine patches (barrier removal, `-dple` paired repacking, AVX2 DeltaNet + non-temporal checkpoints, 2 MiB HugePages, `GOMP_SPINCOUNT`).
- Full speculative chain (`blk.40` `Q2_K`, `QWEN4_MTP_K=2`, `16k` draft shortlist, `suffix:8`): the target model verifies every drafted token against its own logits.
- `-dple` (20.3 GiB n-gram table on NVMe): identical lookup values read from SSD instead of RAM.

**Real trade-offs (and how to revert each one):**
1. **Non-Latin scripts & Emoji output (`LatinPure 142k` default shortlist):** CJK, Arabic, Cyrillic, Indic, Thai, and Emoji subwords are masked to `-1e9f` (English, French, Western European accents, Greek/math, and all code are 100% intact). Pass `--full-vocab` to `install.sh` / `qwen4 start` / `deploy_vps.sh`, `$env:QWEN4_FULL_VOCAB="1"` on Windows PowerShell, or `-e FULL_VOCAB=1` in Docker to restore all 248,320 tokens (`~10%` slower, `+117 MiB` RAM).
2. **Hyper-Connection precision (`gsq3-hcq5` vs `gsq3-pro`):** Default `gsq3-hcq5` uses `Q5_0_R4` Hyper-Connections (`14.02 GiB` RSS, `10/10` Pass@2). Build with `scripts/deploy_vps.sh --profile gsq3-pro` if you prefer `Q8_0` (`+0.7 GiB` RAM).
3. **Long-tail expert recall (`-ser 4,0.40`):** Skips weak secondary experts (`< 40%` of the top router score, always keeping >= 4). Unnoticeable on code, can slightly thin niche trivia or creative prose. Remove `-ser` for full 8/8 routing (`~20%` slower).
4. **Context, prompt-eval speed & concurrency (`-np 1` vs `--parallel N`):** Default caps context at `32k` on >= 24 GB RAM (`8k` on 8–16 GB RAM, zero swap) and 1 active stream with `suffix:8 + mtp:4`. Pass `--parallel N` (or `-e PARALLEL=N` in Docker) for concurrent multi-user serving: `qwen4` automatically omits `--spec-type` (required by `ik_llama.cpp` for `-np > 1`), reducing RSS by `~520 MiB` and delivering `+15.6%` higher aggregate throughput on 4 concurrent requests (`31.13` vs `26.92 tok/s`) with zero queue wait. Pass `--code-vocab` (`98,304` rows, `108 MiB`, keeps all ASCII `< 98,304` including ```` ``` ```` + 4,096 French accented tokens, drops rarer European/Malay subwords above 98k) or `--spec-autotune` (single-stage MTP autotuner, `+7.6%` at 13.3k context) when optimizing for coding or long contexts. Hybrid Qwen4 KV is cheap (main compute does not grow with `-c`), so **`128k–256k` is viable on 32 GB** for coding agents (`--ctx 262144 --cache-ram 4096 --no-reasoning`). The 32 GB preset now uses `--cache-ram 4096` (a cap, not an allocation): `512` cannot hold a ~69k-token agent prompt. A filled 16k+ prompt is already the decode bottleneck; the larger cap is not a speed win. On DDR4 AVX2 (`cx53`), cold prompt reading runs at **`135–165 tok/s`** (~60s once for a brand-new 10k-token file, then `~9 ms` prefix-cache restore), and decode slows at `13k–17k+` active context (`17–20 tok/s`). Generic KVM AVX2 guests without AVX-512 typically land in the **`20–35 tok/s`** short-decode band, not the `45–85 tok/s` AVX-512/DDR5 headline. In `--low-ram` (`8 GB`), cold topic switches stall briefly (`~7.5 tok/s`) while waking cold experts from NVMe before warming back to `13+ tok/s`. Use `--no-reasoning` / `-rea off` for coding-agent tool APIs so thinking tokens do not steal the slot.

---

## Architecture & The 15 C++/SIMD Patches

All 15 patches live in a single reproducible script ([patches/patch_ik_llama.py](patches/patch_ik_llama.py), rebased onto `ik_llama.cpp@7d93f1eef`):

| # | CPU Bottleneck | Patch | Effect |
|---:|---|---|---|
| 1 | 82% of per-token RAM reads come from the dense trunk | Surgical `COPY` + `--custom-q` (`llama-quantize.cpp`) | Keeps 256 GSQ3 or QUASAR-QAT experts + `F32` routers intact (or opt-in `gsq3-hcq5-q8r`); repacks trunk to `Q4_0_R8` & `hc_*` to `Q5_0_R4` (`13.16 GiB` GSQ3, `11.79 GiB` QUASAR `IQ2_S`) |
| 2 | Running 8/8 experts on trivial syntax tokens & norm overshoot | CPU `-ser` + `O(k*256)` partial top-k + *Watch Your Norms* Token-α (`arXiv:2612.13386`, `llama-build-context.cpp`, `ggml.c`) | Preserves un-thresholded top-8 sum at `[k..2k)` for zero-sort Token-α normalization (`+4.7 pp` MTP acc, `2x` Pass@1 on Swift coding A/B) |
| 3 | DTLB thrashing across 3.4M 4 KB pages | Linux `MADV_HUGEPAGE` on `>= 2 MiB` buffers (`ggml-backend.cpp`) | Active weights sit in 2 MiB `AnonHugePages` |
| 4 | Slow MTP drafting on full 248k head & 8 experts | Lossless `QWEN4_MTP_K=2` + `16k` draft shortlist (`qwen4_shortlist.h`, `build_qwen4exp.cpp`) | `15.16x` smaller draft head, `2.24x` faster drafting, 0% math drift |
| 5 | Cold OpenMP spin-down across 40 MoE layers | `suffix:8 + mtp:4`, `-dple`, `Q8_0` KV, `GOMP_SPINCOUNT=300000` | Warm threads, 20.3 GiB n-gram on NVMe, `14.02 GiB` RSS |
| 6 | ~1,935 cross-thread barriers per token | L1 stack quant + noop-skip lookahead + 1-tok MoE fast path + padded sync (`ggml.c`) | Eliminates ~480 internal barriers/token on decode & draft |
| 7 | 220 paired tensors stuck un-repacked on `-dple` mmap | Promote `create_pair` parents to HugePage RAM + `MADV_DONTNEED` (`llama.cpp`) | Repacks 631+ tensors (up from 411) to `Q4_0_R8` / `Q5_0_R4` / `Q8_0_R8` |
| 8 | Unfused Hyper-Connection elementwise ops | Fused AVX2/AVX-512 `qwen4_hc_combine_cb` + `qwen4_hc_scale_silu_cb` (`build_qwen4exp.cpp`) | Removes intermediate memory passes per layer |
| 9 | Scalar AVX2 DeltaNet + L3-polluting checkpoints + 248k head + macOS `-dple`/`-dexp` disabled upstream | AVX2 DeltaNet + `_mm256/512_stream_ps` NT checkpoints + zero-pad `LatinPure 142k` + AVX-512 fallbacks + macOS `__APPLE__` `-dple`/`-dexp` `madvise` | Avoids RFO DRAM traffic & L3 eviction, `-117 MiB/tok` head bandwidth, cuts macOS RAM from `34.2 -> 14.5 GiB` (`10x` faster boot, `2.3x` faster decode) |
| 10 | DFlash/DFlash2 breaks with target shortlists & over-drafts prose | `16k` `Q4_0_R8` draft shortlist (`build_dflash.cpp`) + `p_min` lattice early-stop (`speculative-dflash-impl.h`) | Fixes DFlash2 alongside `QWEN4_SHORTLIST_FILE`, cuts draft head `15.16x` (`18 MiB`), `+6.2%` to `+22.6%` DFlash2 speed via `p_min=0.35` (opt-in `--draft-model`) |
| 11 | Scalar Pass-1 L1 spills & 6-op clamp in AVX2 DeltaNet prefill | Register-tiled AVX2+FMA `iqk_fused_delta_net_rows` (`iqk_mul_mat.cpp`) | Keeps `kRows=32` accumulators in 8 YMM regs; `+11.3%` to `+13.5%` faster 3k prefill on AVX2 (`114.4 -> 129.8 tok/s` server, `130.8 -> 145.6` CLI) |
| 12 | CPU `GGML_ABORT` crash above ~2k context (`ik_llama.cpp #3105`) | Adaptive `32/8/1` thread grain in `iqk_indexer_topk` (`iqk_mul_mat.cpp`) | Handles Qwen4 pooled keys (`ceil(n_kv/4)`) not divisible by 32 during decode/MTP (fixes crashes on 75% of context lengths `> 2048`) |
| 13 | NUMA affinity overwrites caller `numactl`/`taskset` mask (`#3171`) | Intersect & restore `g_state.numa.cpuset` (`ggml.c`) | Preserves multi-CCD / P-core pinning under `--numa` |
| 14 | Hardcoded `3*n_pad` QSA sparse-gather crossover (`#3174`) | Configurable `QWEN4_QSA_RATIO` override (`build_qwen4exp.cpp`) | Defaults to `3`; tunable for long-context CPU prefill |
| 15 | `response_format: json_schema` bans `<tool_call>` in agent loops | Combined `tools` OR `json_schema` PEG choice (`chat-auto-parser-generator.cpp`) | Fixes 0-tool-call hallucination in structured-output agents (both JSON agent tasks pass with real tool calls) |

<details>
<summary>View full inference pipeline diagram (<code>assets/architecture.png</code>)</summary>

<p align="center">
  <img src="assets/architecture.png" alt="Qwen4-35B-A3B pure-CPU inference architecture on patched ik_llama.cpp showing lossless Suffix and Fast-MTP speculation, GSQ3-HCQ5-F32R quantization, AVX2 DeltaNet non-temporal checkpoints, zero-pad LatinPure 142k shortlist, 2 MiB HugePages, and NVMe offloading" width="100%">
</p>
</details>

---

## Local Desktop Hardware Notes (Pure CPU)

- **Best pure-CPU desktop (`x86_64`):** **AMD Ryzen 7000/8000/9000** (Zen 4/5 AVX-512 + 32 GB dual-channel DDR5 + NVMe) delivers high DDR5 bandwidth for CPU MoE inference (*estimated ~35–55 tok/s chat / ~55–75 tok/s code*).
- **Intel hybrid desktops (12th–14th gen):** `qwen4` auto-pins to physical P-cores via `/sys/devices/cpu_core/cpus`. Directly **measured** on Intel Core i9-12900K (8 P-cores, AVX2, local NVMe): **`14.2–20.3 tok/s`**, **`9 s`** cold boot, `14.0 GiB` RSS.
- **macOS Apple Silicon (M1–M6, pure CPU NEON, 0% GPU):** `patches/patch_ik_llama.py` enables `-dple` (20.3 GiB n-gram on NVMe) and `-dexp` (`--low-ram`) natively on macOS, cutting RAM from `34.2 GiB` down to `14.5 GiB` (or `~2.7 GiB` initial RSS in `--low-ram`). Directly **measured** on **Mac Mini Apple M6** (`12c`, `32 GB`, `-t 10`): **`3.96s`** cold boot, **`47.8 tok/s`** chat, **`51.9 tok/s`** pure code, **`54.2–61.0 tok/s`** refactor (`164–184 tok/s` prompt), and **`41.5 tok/s`** (`0.61s` boot) in `--low-ram`. Directly **measured** on **MacBook Air Apple M5** (`10c`, `24 GB`, loaded desktop with ~15 GB background apps): **`16.4–20.3 tok/s`**. Macs with `<= 16 GB` unified RAM automatically default to `--low-ram` (`-dple -dexp`) to avoid swap thrashing. If you prefer Apple Metal GPU acceleration on a 32 GB+ Mac, GPU runtimes (`llama.cpp` Metal, MLX) can also leverage the GPU cores.

---

## Credits & License

Built on top of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Alibaba Qwen Team), [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (UkisAI, optional `--variant swift`), [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (ISTA-DASLab), [`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) (QUASAR-QAT, optional `--profile quasar2s`), and [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow).

MIT License: see [LICENSE](LICENSE).

---

<p align="center">
  <img src="assets/qwen4-cpu-mark.svg" alt="qwen4-cpu" width="32" height="32"><br>
  <sub><b>qwen4-cpu</b> &nbsp;&middot;&nbsp; Engineered by <a href="https://github.com/alexfrih">Alexandre Frih</a> &nbsp;&middot;&nbsp; MIT License</sub>
</p>

## How we fix

**Root-cause fix, never a band-aid or a hack.** Before proposing a fix, and again before calling it done: name the
cause in one sentence, check that the fix holds for every user, machine and vendor (no special-casing, nothing
hardcoded for one case), and add the test that fails without it. A stopgap is allowed only when production is down:
say it is one, and replace it in the same piece of work.
