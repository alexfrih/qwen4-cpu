#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
PORT="${PORT:-8080}"
BACKEND_PORT="${BACKEND_PORT:-8081}"
HOST="${HOST:-0.0.0.0}"
HF_MODEL_REPO="${HF_MODEL_REPO:-alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF}"
HF_NGRAM_REPO="${HF_NGRAM_REPO:-ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF}"
VARIANT="${VARIANT:-base}"
LOW_RAM="${LOW_RAM:-auto}"
FULL_VOCAB="${FULL_VOCAB:-0}"
CODE_VOCAB="${CODE_VOCAB:-0}"
PARALLEL="${PARALLEL:-1}"
DRAFT_MODEL="${DRAFT_MODEL:-}"
DFLASH_N_MAX="${DFLASH_N_MAX:-4}"
DFLASH_P_MIN="${DFLASH_P_MIN:-0.35}"
SPEC_AUTOTUNE="${SPEC_AUTOTUNE:-0}"
CTX="${CTX:-auto}"
THREADS="${THREADS:-auto}"
API_KEY="${API_KEY:-}"
ALLOW_CUSTOM_BACKEND="${ALLOW_CUSTOM_BACKEND:-0}"

if ! [[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  echo "[qwen4-docker] ERROR: PARALLEL must be a positive integer (got '$PARALLEL')" >&2
  exit 1
fi
if [[ -n "$DRAFT_MODEL" && ! -f "$DRAFT_MODEL" ]]; then
  echo "[qwen4-docker] ERROR: DRAFT_MODEL file not found: $DRAFT_MODEL" >&2
  exit 1
fi

case "$VARIANT" in
  base)  MODEL_PREFIX="Qwen4" ;;
  swift) MODEL_PREFIX="Swift-Qwen4" ;;
  *) echo "[qwen4-docker] ERROR: Unknown VARIANT '$VARIANT' (expected: base or swift)" >&2; exit 1 ;;
esac
SHARD1_NAME="${MODEL_PREFIX}-GSQ3-HCQ5-F32R-00001-of-00002.gguf"
SHARD2_NAME="${MODEL_PREFIX}-GSQ3-HCQ5-F32R-00002-of-00002.gguf"

mkdir -p "$DATA_DIR/models"

# Detect effective container RAM limit (cgroup v2 -> cgroup v1 -> /proc/meminfo)
HOST_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 16777216)"
RAM_BYTES="$(( HOST_KB * 1024 ))"
if [[ -f /sys/fs/cgroup/memory.max ]]; then
  CG_MAX="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)"
  if [[ "$CG_MAX" =~ ^[0-9]+$ ]] && [[ "$CG_MAX" -lt "$RAM_BYTES" ]]; then
    RAM_BYTES="$CG_MAX"
  fi
elif [[ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
  CG_MAX="$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo 0)"
  if [[ "$CG_MAX" =~ ^[0-9]+$ ]] && [[ "$CG_MAX" -gt 0 ]] && [[ "$CG_MAX" -lt "$RAM_BYTES" ]]; then
    RAM_BYTES="$CG_MAX"
  fi
fi
RAM_GB="$(( RAM_BYTES / 1073741824 ))"

# Auto-pick AVX-512 (x86-64-v4 + VNNI + VBMI) -> AVX2+VNNI -> AVX2 binary at runtime
ENGINE="/app/bin/qwen4-server-linux-x86_64-avx2"
ISA="AVX2"
if grep -qE '\bavx512f\b' /proc/cpuinfo 2>/dev/null && \
   grep -qE '\bavx512bw\b' /proc/cpuinfo 2>/dev/null && \
   grep -qE '\bavx512dq\b' /proc/cpuinfo 2>/dev/null && \
   grep -qE '\bavx512vl\b' /proc/cpuinfo 2>/dev/null && \
   grep -qE '\bavx512_?vnni\b' /proc/cpuinfo 2>/dev/null && \
   grep -qE '\bavx512_?vbmi\b' /proc/cpuinfo 2>/dev/null && \
   [[ -x /app/bin/qwen4-server-linux-x86_64-avx512 ]]; then
  ENGINE="/app/bin/qwen4-server-linux-x86_64-avx512"
  ISA="AVX-512"
elif grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx_?vnni\b' /proc/cpuinfo 2>/dev/null && \
     [[ -x /app/bin/qwen4-server-linux-x86_64-avx2-vnni ]]; then
  ENGINE="/app/bin/qwen4-server-linux-x86_64-avx2-vnni"
  ISA="AVX2+VNNI"
fi

if [[ "$THREADS" = "auto" ]]; then
  THREADS="$(nproc 2>/dev/null || echo 4)"
  [[ "$THREADS" -gt 16 ]] && THREADS="16"
fi

if [[ "$LOW_RAM" = "auto" ]]; then
  if [[ "$RAM_GB" -lt 15 ]]; then
    LOW_RAM="1"
  else
    LOW_RAM="0"
  fi
fi

MEM_FLAGS=(-dple -rtr --no-mmap)
BATCH_FLAGS=(-b 2048 -ub 1024)
CACHE_RAM="4096"
DEFAULT_CTX="32768"
if [[ "$LOW_RAM" = "1" ]]; then
  MEM_FLAGS=(-dple -dexp)
  BATCH_FLAGS=(-b 512 -ub 512)
  CACHE_RAM="128"
  DEFAULT_CTX="8192"
elif [[ "$RAM_GB" -lt 22 ]]; then
  BATCH_FLAGS=(-b 512 -ub 512)
  CACHE_RAM="128"
  DEFAULT_CTX="8192"
fi
if [[ "$CTX" = "auto" ]]; then
  if [[ "$PARALLEL" -gt 1 ]]; then
    if [[ "$LOW_RAM" = "1" || "$RAM_GB" -lt 22 ]]; then
      CTX="4096"
    else
      CTX="8192"
    fi
  else
    CTX="$DEFAULT_CTX"
  fi
fi
# CTX is per-slot context (advertised to Web UI); llama-server splits -c evenly across -np slots
TOTAL_CTX="$(( CTX * PARALLEL ))"
if [[ "$TOTAL_CTX" -ge 65536 ]] && [[ "$CACHE_RAM" -lt 4096 ]]; then
  CACHE_RAM="4096"
fi

echo "[qwen4-docker] ISA=${ISA} | Threads=${THREADS} | RAM=${RAM_GB} GiB | VARIANT=${VARIANT} | LOW_RAM=${LOW_RAM} | CTX=${CTX}/slot (${TOTAL_CTX} total) | PARALLEL=${PARALLEL}"

# Start Web Chat immediately so browser gets live status while weights download/load
WEB_ARGS=(
  /app/webui/server.py
  --host "$HOST" --port "$PORT"
  --backend "http://127.0.0.1:${BACKEND_PORT}"
  --model qwen4-35b-a3b
  --ctx-size "$CTX"
)
[[ "$ALLOW_CUSTOM_BACKEND" = "1" ]] && WEB_ARGS+=(--allow-custom-backend)
API_KEY_FILE=""
if [[ -n "$API_KEY" ]]; then
  export QWEN4_API_KEY="$API_KEY"
  API_KEY_FILE="/tmp/.qwen4_api_key.$$"
  (umask 077; printf '%s\n' "$API_KEY" > "$API_KEY_FILE")
fi

python3 "${WEB_ARGS[@]}" &
WEB_PID=$!

cleanup() {
  kill "$WEB_PID" 2>/dev/null || true
  [[ -n "${LLAMA_PID:-}" ]] && kill "$LLAMA_PID" 2>/dev/null || true
  [[ -n "$API_KEY_FILE" ]] && rm -f "$API_KEY_FILE" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Download pre-converted GGUF + shortlists + ngram table into /data if not already present (offline-safe & resumable)
python3 - "$DATA_DIR" "$HF_MODEL_REPO" "$HF_NGRAM_REPO" "$SHARD1_NAME" "$SHARD2_NAME" <<'PY'
import concurrent.futures, os, pathlib, sys, threading, time, urllib.request

data_dir = pathlib.Path(sys.argv[1])
hf_model = sys.argv[2]
hf_ngram = sys.argv[3]
shard1_name = sys.argv[4]
shard2_name = sys.argv[5]
models_dir = data_dir / "models"

for dest, min_sz, url in [
    (data_dir / "qwen4_sl_16k.bin", 65540, f"https://huggingface.co/{hf_model}/resolve/main/qwen4_sl_16k.bin"),
    (data_dir / "qwen4_sl_latin_pure.bin", 568836, f"https://huggingface.co/{hf_model}/resolve/main/qwen4_sl_latin_pure.bin"),
]:
    if dest.exists() and dest.stat().st_size >= min_sz:
        continue
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-cpu-docker/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    if len(data) < min_sz:
        raise IOError(f"short shortlist read for {dest.name}: {len(data)} < {min_sz}")
    tmp.write_bytes(data)
    os.replace(tmp, dest)

def download_parallel(dest: pathlib.Path, url: str, workers: int = 12):
    # Offline-safe: dest is only created via atomic os.replace() once all bytes succeed
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"[qwen4-docker] Cached {dest.name} ({dest.stat().st_size / (1024**3):.2f} GiB)", flush=True)
        return
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "qwen4-cpu-docker/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        size = int(r.headers["Content-Length"])
        final_url = r.geturl()
    if dest.exists() and dest.stat().st_size == size:
        print(f"[qwen4-docker] Cached {dest.name} ({size / (1024**3):.2f} GiB)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    done_log = dest.with_suffix(dest.suffix + ".part.done")
    chunk = 32 * 1024 * 1024
    all_ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]

    completed = set()
    if tmp.exists() and tmp.stat().st_size == size and done_log.exists():
        for line in done_log.read_text(errors="ignore").splitlines():
            if line.strip().isdigit():
                completed.add(int(line.strip()))
    else:
        with open(tmp, "wb") as f:
            f.truncate(size)
        done_log.write_text("")

    ranges = [rng for rng in all_ranges if rng[0] not in completed]
    done = sum((e - s + 1) for (s, e) in all_ranges if s in completed)
    if done > 0:
        print(f"[qwen4-docker] Resuming {dest.name} from {done / (1024**3):.2f}/{size / (1024**3):.2f} GiB", flush=True)

    t0 = time.monotonic()
    last_print = 0.0
    log_lock = threading.Lock()

    def fetch(rng):
        s, e = rng
        target_url = final_url
        for attempt in range(5):
            try:
                r_req = urllib.request.Request(target_url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "qwen4-cpu-docker/1.0"})
                with urllib.request.urlopen(r_req, timeout=90) as resp:
                    data = resp.read()
                if len(data) != (e - s + 1):
                    raise IOError(f"short read {len(data)} != {e - s + 1}")
                fd = os.open(tmp, os.O_RDWR)
                try:
                    os.pwrite(fd, data, s)
                finally:
                    os.close(fd)
                with log_lock:
                    with open(done_log, "a") as lf:
                        lf.write(f"{s}\n")
                return len(data)
            except Exception:
                if attempt == 4:
                    raise
                target_url = url
                time.sleep(1 + attempt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for n in pool.map(fetch, ranges):
            done += n
            now = time.monotonic()
            if now - last_print >= 3.0 or done == size:
                dt = max(0.1, now - t0)
                print(f"[qwen4-docker] {dest.name}: {done*100/size:5.1f}% ({done/(1024**3):.2f}/{size/(1024**3):.2f} GiB · {(done/1e6)/dt:.1f} MB/s)", flush=True)
                last_print = now
    os.replace(tmp, dest)
    done_log.unlink(missing_ok=True)

shard2 = models_dir / shard2_name

# Backward-compatible migration & cross-variant reuse (safe on Windows NTFS bind mounts, zero symlinks)
if not shard2.exists() and not shard2.is_symlink():
    for sibling_name in (
        "Qwen4-GSQ3-HCQ5-F32R-00002-of-00002.gguf",
        "Swift-Qwen4-GSQ3-HCQ5-F32R-00002-of-00002.gguf",
        "Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ):
        cand = models_dir / sibling_name
        if cand != shard2 and cand.exists() and cand.stat().st_size > 1_000_000_000:
            try:
                os.link(cand, shard2)
                print(f"[qwen4-docker] Reused {cand.name} as {shard2.name}", flush=True)
            except OSError as exc:
                if sibling_name == "Qwen4-35B-A3B-ngram-Q8_0.gguf":
                    os.replace(cand, shard2)
                else:
                    print(f"[qwen4-docker] Could not hard-link {cand.name} ({exc}); will download shard 2", flush=True)
            break

for dest, url in [
    (models_dir / shard1_name,
     f"https://huggingface.co/{hf_model}/resolve/main/{shard1_name}"),
    (shard2,
     f"https://huggingface.co/{hf_ngram}/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
]:
    download_parallel(dest, url)
PY

export CUDA_VISIBLE_DEVICES=""
export GOMP_SPINCOUNT=300000
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-ACTIVE}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export QWEN4_DRAFT_SHORTLIST_FILE="$DATA_DIR/qwen4_sl_16k.bin"
export QWEN4_MTP_K=2
if [[ "$FULL_VOCAB" != "1" ]]; then
  if [[ "$CODE_VOCAB" = "1" ]]; then
    if [[ ! -f "$DATA_DIR/qwen4_sl_code_96k.bin" && -f /app/scripts/make_shortlist.py ]]; then
      python3 /app/scripts/make_shortlist.py --mode code --size 98304 \
        --tiktoken "$DATA_DIR/tiktoken.model" --output "$DATA_DIR/qwen4_sl_code_96k.bin" || true
    fi
    if [[ -f "$DATA_DIR/qwen4_sl_code_96k.bin" ]]; then
      export QWEN4_SHORTLIST_FILE="$DATA_DIR/qwen4_sl_code_96k.bin"
    else
      export QWEN4_SHORTLIST_FILE="$DATA_DIR/qwen4_sl_latin_pure.bin"
    fi
  else
    export QWEN4_SHORTLIST_FILE="$DATA_DIR/qwen4_sl_latin_pure.bin"
  fi
fi

LLAMA_ARGS=(
  -m "$DATA_DIR/models/${SHARD1_NAME}"
  --alias qwen4-35b-a3b
  --host 127.0.0.1 --port "$BACKEND_PORT"
  -ngl 0 -t "$THREADS" -tb "$THREADS" -c "$TOTAL_CTX" -np "$PARALLEL"
  -fa on "${BATCH_FLAGS[@]}"
  --cache-ram "$CACHE_RAM" --ctx-checkpoints-interval 512
  -ctk q8_0 -ctv q8_0
  "${MEM_FLAGS[@]}"
  -ser 4,0.40
)
# ik_llama.cpp restricts speculative decoding to -np 1; omit --spec-type cleanly when PARALLEL > 1
if [[ "$PARALLEL" -gt 1 ]]; then
  if [[ -n "$DRAFT_MODEL" || "$SPEC_AUTOTUNE" = "1" ]]; then
    echo "[qwen4-docker] NOTE: disabling speculative decoding (DRAFT_MODEL/SPEC_AUTOTUNE) because PARALLEL=${PARALLEL} uses batched multi-slot decode"
  fi
else
  if [[ -n "$DRAFT_MODEL" ]]; then
    if [[ "$DFLASH_P_MIN" != "0" && "$DFLASH_P_MIN" != "0.0" ]]; then
      LLAMA_ARGS+=(--model-draft "$DRAFT_MODEL" --spec-type "dflash:n_max=${DFLASH_N_MAX},p_min=${DFLASH_P_MIN}")
    else
      LLAMA_ARGS+=(--model-draft "$DRAFT_MODEL" --spec-type "dflash:n_max=${DFLASH_N_MAX}")
    fi
    [[ "$SPEC_AUTOTUNE" = "1" ]] && LLAMA_ARGS+=(--spec-autotune)
  elif [[ "$SPEC_AUTOTUNE" = "1" ]]; then
    LLAMA_ARGS+=(--spec-type mtp:n_max=4,p_min=0.50 --spec-autotune)
  else
    LLAMA_ARGS+=(--spec-type suffix:n_max=8 --spec-type mtp:n_max=4,p_min=0.50)
  fi
fi
if [[ "${REASONING:-auto}" = "off" || "${REASONING:-}" = "0" ]]; then
  LLAMA_ARGS+=(--jinja -rea off)
else
  LLAMA_ARGS+=(--jinja --reasoning auto --reasoning-format deepseek --reasoning-effort low --reasoning-budget 768)
fi
[[ -n "$API_KEY_FILE" ]] && LLAMA_ARGS+=(--api-key-file "$API_KEY_FILE")

echo "[qwen4-docker] Starting Qwen4-35B-A3B on pure CPU (${ISA}, ${THREADS}t)..."
"$ENGINE" "${LLAMA_ARGS[@]}" &
LLAMA_PID=$!

wait -n "$WEB_PID" "$LLAMA_PID"
