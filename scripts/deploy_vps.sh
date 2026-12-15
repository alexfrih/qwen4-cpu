#!/usr/bin/env bash
# Reproducible 1-command Ubuntu 24.04/26.04 CPU VPS deployment for qwen4-cpu (Qwen4-35B-A3B, zero GPU).
# Prebuilt binaries need glibc >= 2.35 (24.04+). Ubuntu 26.04 is the current VPS image that
# satisfies that and avoids pip-vs-apt huggingface_hub fights (download GGUF with aria2/curl).
# Usage:
#   sudo bash scripts/deploy_vps.sh [--variant base|swift] [--profile gsq3-hcq5|quasar2s|gsq3-hcq5-q8r|gsq3-pro|gsq2-pro|gsq3-compact] [--port 8080] [--api-key sk-...] [--parallel 1] [--code-vocab] [--draft-model PATH] [--spec-autotune] [--low-ram] [--full-vocab] [--no-webui] [--no-reasoning]
set -euo pipefail

VARIANT="base"
PROFILE="gsq3-hcq5"
PORT="8080"
BACKEND_PORT="8081"
API_KEY=""
THREADS="$(nproc)"
CTX="32768"
CACHE_RAM="4096"
SER="4,0.40"
PARALLEL="1"
LOW_RAM="0"
FULL_VOCAB="0"
CODE_VOCAB="0"
DRAFT_MODEL=""
DFLASH_N_MAX="4"
DFLASH_P_MIN="0.35"
SPEC_AUTOTUNE="0"
NO_REASONING="0"
WITH_WEBUI="1"
INSTALL_DIR="/opt/qwen4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --cache-ram) CACHE_RAM="$2"; shift 2 ;;
    --ser) SER="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --low-ram) LOW_RAM="1"; shift ;;
    --full-vocab) FULL_VOCAB="1"; shift ;;
    --code-vocab) CODE_VOCAB="1"; shift ;;
    --draft-model) DRAFT_MODEL="$2"; shift 2 ;;
    --dflash-n-max) DFLASH_N_MAX="$2"; shift 2 ;;
    --dflash-p-min) DFLASH_P_MIN="$2"; shift 2 ;;
    --spec-autotune) SPEC_AUTOTUNE="1"; shift ;;
    --no-reasoning) NO_REASONING="1"; shift ;;
    --no-webui) WITH_WEBUI="0"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [ "$VARIANT" = "swift" ]; then
  SRC_HF_REPO="ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
  MODEL_PREFIX="Swift-Qwen4"
elif [ "$VARIANT" = "base" ]; then
  SRC_HF_REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
  MODEL_PREFIX="Qwen4"
else
  echo "Unknown --variant: $VARIANT (expected: base or swift)" >&2
  exit 1
fi
if ! [[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --parallel must be a positive integer (got '$PARALLEL')" >&2
  exit 1
fi
if [ -n "$DRAFT_MODEL" ]; then
  if [ ! -f "$DRAFT_MODEL" ]; then
    echo "ERROR: --draft-model file not found: $DRAFT_MODEL" >&2
    exit 1
  fi
  DRAFT_MODEL="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$DRAFT_MODEL")"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DEBIAN_FRONTEND=noninteractive

echo "=== [1/5] Installing build dependencies ==="
apt-get update -qq && apt-get install -y -qq build-essential cmake ninja-build git aria2 python3 curl >/dev/null
mkdir -p "$INSTALL_DIR/models" "$INSTALL_DIR/bin"

echo "=== [2/5] Cloning & patching ik_llama.cpp ==="
IK_COMMIT="${QWEN4_IK_COMMIT:-7d93f1eef231b2380844ebb5ea7ff73e5af6ef8c}"
if [ ! -d "$INSTALL_DIR/ik_llama.cpp" ]; then
  git clone --filter=blob:none -q https://github.com/ikawrakow/ik_llama.cpp.git "$INSTALL_DIR/ik_llama.cpp"
  git -C "$INSTALL_DIR/ik_llama.cpp" checkout -q "$IK_COMMIT"
else
  git -C "$INSTALL_DIR/ik_llama.cpp" checkout -- .
  git -C "$INSTALL_DIR/ik_llama.cpp" fetch -q origin "$IK_COMMIT" || true
  git -C "$INSTALL_DIR/ik_llama.cpp" checkout -q "$IK_COMMIT"
  rm -f "$INSTALL_DIR/ik_llama.cpp/src/graphs/qwen4_shortlist.h"
fi
python3 "$SCRIPT_DIR/patches/patch_ik_llama.py" "$INSTALL_DIR/ik_llama.cpp"

echo "=== [3/5] Compiling native LTO CPU binaries + downloading GSQ weights in parallel ==="
cmake -S "$INSTALL_DIR/ik_llama.cpp" -B "$INSTALL_DIR/ik_llama.cpp/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
  -DCMAKE_AR="$(command -v gcc-ar || command -v ar)" \
  -DCMAKE_RANLIB="$(command -v gcc-ranlib || command -v ranlib)" \
  -DCMAKE_C_FLAGS="-O3 -march=native -flto=auto -fno-math-errno -fno-trapping-math" \
  -DCMAKE_CXX_FLAGS="-O3 -march=native -flto=auto -fno-math-errno -fno-trapping-math" \
  -DCMAKE_EXE_LINKER_FLAGS="-flto=auto" >/dev/null
cmake --build "$INSTALL_DIR/ik_llama.cpp/build" -j "$THREADS" --target llama-cli llama-quantize llama-server >/tmp/ik_build.log 2>&1 &
BUILD_PID=$!

NGRAM_NAME="Qwen4-35B-A3B-ngram-Q8_0.gguf"
NGRAM_URL="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
if [ "$PROFILE" = "quasar2s" ]; then
  if [ "$VARIANT" = "swift" ]; then
    SRC_HF_REPO="QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF"
  else
    SRC_HF_REPO="QUASAR-QAT/Qwen4-35B-A3B-GGUF"
  fi
  SRC_NAME="${MODEL_PREFIX}-35B-A3B-QUASAR-IQ2_S-00001-of-00002.gguf"
  OUT_PRE="$INSTALL_DIR/models/${MODEL_PREFIX}-QUASAR2S-HCQ5-F32R"
  NGRAM_NAME="Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
  # QUASAR-QAT hosts the identical IQ4_NL n-gram shard (sha256: 284ea283...) as *-00002-of-00002.gguf
  NGRAM_URL="https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-QUASAR-IQ2_S-00002-of-00002.gguf"
elif [ "$PROFILE" = "gsq2-pro" ]; then
  SRC_NAME="${MODEL_PREFIX}-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
  OUT_PRE="$INSTALL_DIR/models/${MODEL_PREFIX}-GSQ2-ActiveSlim-Pro"
elif [ "$PROFILE" = "gsq3-hcq5" ]; then
  SRC_NAME="${MODEL_PREFIX}-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
  OUT_PRE="$INSTALL_DIR/models/${MODEL_PREFIX}-GSQ3-HCQ5-F32R"
elif [ "$PROFILE" = "gsq3-hcq5-q8r" ]; then
  SRC_NAME="${MODEL_PREFIX}-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
  OUT_PRE="$INSTALL_DIR/models/${MODEL_PREFIX}-GSQ3-HCQ5-Q8R"
else
  SRC_NAME="${MODEL_PREFIX}-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
  OUT_PRE="$INSTALL_DIR/models/${MODEL_PREFIX}-GSQ3-ActiveSlim-Pro"
fi

aria2c -q -x 16 -s 16 -k 16M --allow-overwrite=false -d "$INSTALL_DIR/models" -o "$SRC_NAME" \
  "https://huggingface.co/${SRC_HF_REPO}/resolve/main/$SRC_NAME" &
P1=$!
# Shard 2 (20.5B n-gram table) is byte-for-byte identical between base Qwen4 and Swift-Qwen4
aria2c -q -x 16 -s 16 -k 16M --allow-overwrite=false -d "$INSTALL_DIR/models" -o "$NGRAM_NAME" \
  "$NGRAM_URL" &
P2=$!

python3 "$SCRIPT_DIR/scripts/make_shortlist.py" --mode draft --tiktoken "$INSTALL_DIR/tiktoken.model" --output "$INSTALL_DIR/qwen4_sl_16k.bin"
python3 "$SCRIPT_DIR/scripts/make_shortlist.py" --mode latin-pure --tiktoken "$INSTALL_DIR/tiktoken.model" --output "$INSTALL_DIR/qwen4_sl_latin_pure.bin"
if [ "$CODE_VOCAB" = "1" ]; then
  python3 "$SCRIPT_DIR/scripts/make_shortlist.py" --mode code --size 98304 --tiktoken "$INSTALL_DIR/tiktoken.model" --output "$INSTALL_DIR/qwen4_sl_code_96k.bin"
fi
wait "$P1" "$P2"
wait "$BUILD_PID" || { tail -n 50 /tmp/ik_build.log; exit 1; }
cp "$INSTALL_DIR/ik_llama.cpp/build/bin/"{llama-cli,llama-quantize,llama-server} "$INSTALL_DIR/bin/"

echo "=== [4/5] Building $PROFILE ==="
python3 "$SCRIPT_DIR/scripts/build_activeslim_pro.py" \
  --quantize-bin "$INSTALL_DIR/bin/llama-quantize" \
  --input "$INSTALL_DIR/models/$SRC_NAME" \
  --ngram "$INSTALL_DIR/models/$NGRAM_NAME" \
  --output-prefix "$OUT_PRE" \
  --profile "$PROFILE" \
  --threads "$THREADS"

echo "=== [5/5] Installing systemd service (qwen4.service + SOTA Web Chat) ==="
API_FLAG=""
if [ -n "$API_KEY" ]; then
  (umask 077; printf '%s\n' "$API_KEY" > "$INSTALL_DIR/.api_key")
  API_FLAG="--api-key-file $INSTALL_DIR/.api_key"
fi
REASONING_FLAGS="--jinja --reasoning auto --reasoning-format deepseek --reasoning-effort low --reasoning-budget 768"
if [ "$NO_REASONING" = "1" ]; then
  REASONING_FLAGS="--jinja -rea off"
fi

LLAMA_HOST="0.0.0.0"
LLAMA_PORT="$PORT"
if [ "$WITH_WEBUI" = "1" ]; then
  LLAMA_HOST="127.0.0.1"
  LLAMA_PORT="$BACKEND_PORT"
  if [ "$LLAMA_PORT" = "$PORT" ]; then
    LLAMA_PORT="$((PORT + 1))"
  fi
fi

MEM_FLAGS="-dple -rtr --no-mmap"
BATCH_FLAGS="-b 2048 -ub 1024"
HOST_RAM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 33554432)"
HOST_RAM_GB="$(( HOST_RAM_KB / 1048576 ))"
if [ "$LOW_RAM" = "1" ]; then
  # 8-12 GB RAM VPS mode: pure file-backed mmap experts on NVMe + hot experts cached by Linux LRU
  MEM_FLAGS="-dple -dexp"
  BATCH_FLAGS="-b 512 -ub 512"
  if [ "$CTX" = "32768" ]; then
    CTX="$( [ "$PARALLEL" -gt 1 ] && echo 4096 || echo 8192 )"
  fi
  [ "$CACHE_RAM" = "4096" ] && CACHE_RAM="128"
elif [ "$HOST_RAM_GB" -lt 22 ] || [ "$CTX" -le 8192 ]; then
  # 16 GB zero-swap VPS mode: keeps total RSS cleanly under 14.3 GiB
  BATCH_FLAGS="-b 512 -ub 512"
  if [ "$CTX" = "32768" ]; then
    CTX="$( [ "$PARALLEL" -gt 1 ] && echo 4096 || echo 8192 )"
  fi
  [ "$CACHE_RAM" = "4096" ] && CACHE_RAM="128"
elif [ "$PARALLEL" -gt 1 ] && [ "$CTX" = "32768" ]; then
  CTX="8192"
fi
# CTX is per-slot context (advertised to Web UI); llama-server splits -c evenly across -np slots
TOTAL_CTX="$(( CTX * PARALLEL ))"
if [ "$TOTAL_CTX" -ge 65536 ] && [ "$CACHE_RAM" -lt 4096 ]; then
  CACHE_RAM="4096"
fi

TGT_SL_ENV="Environment=\"QWEN4_SHORTLIST_FILE=$INSTALL_DIR/qwen4_sl_latin_pure.bin\""
if [ "$FULL_VOCAB" = "1" ]; then
  TGT_SL_ENV="# Full 248,320 vocabulary enabled (--full-vocab)"
elif [ "$CODE_VOCAB" = "1" ]; then
  TGT_SL_ENV="Environment=\"QWEN4_SHORTLIST_FILE=$INSTALL_DIR/qwen4_sl_code_96k.bin\""
fi

SPEC_FLAGS="--spec-type suffix:n_max=8 --spec-type mtp:n_max=4,p_min=0.50"
if [ "$PARALLEL" -gt 1 ]; then
  if [ -n "$DRAFT_MODEL" ] || [ "$SPEC_AUTOTUNE" = "1" ]; then
    echo "[deploy] NOTE: disabling speculative decoding (--draft-model/--spec-autotune) because --parallel ${PARALLEL} uses batched multi-slot decode"
  fi
  SPEC_FLAGS=""
elif [ -n "$DRAFT_MODEL" ]; then
  if [ "$DFLASH_P_MIN" != "0" ] && [ "$DFLASH_P_MIN" != "0.0" ]; then
    SPEC_FLAGS="--model-draft \"$DRAFT_MODEL\" --spec-type dflash:n_max=${DFLASH_N_MAX},p_min=${DFLASH_P_MIN}"
  else
    SPEC_FLAGS="--model-draft \"$DRAFT_MODEL\" --spec-type dflash:n_max=${DFLASH_N_MAX}"
  fi
  [ "$SPEC_AUTOTUNE" = "1" ] && SPEC_FLAGS="$SPEC_FLAGS --spec-autotune"
elif [ "$SPEC_AUTOTUNE" = "1" ]; then
  SPEC_FLAGS="--spec-type mtp:n_max=4,p_min=0.50 --spec-autotune"
fi

cat > /etc/systemd/system/qwen4.service << EOF
[Unit]
Description=qwen4-cpu Qwen4-35B-A3B $PROFILE (ik_llama.cpp pure CPU)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
$TGT_SL_ENV
Environment="QWEN4_DRAFT_SHORTLIST_FILE=$INSTALL_DIR/qwen4_sl_16k.bin"
Environment="QWEN4_MTP_K=2"
Environment="GOMP_SPINCOUNT=300000"
Environment="OMP_WAIT_POLICY=ACTIVE"
Environment="OMP_PROC_BIND=close"
Environment="CUDA_VISIBLE_DEVICES="
ExecStart=$INSTALL_DIR/bin/llama-server \
  -m ${OUT_PRE}-00001-of-00002.gguf \
  --alias qwen4-35b-a3b \
  --host $LLAMA_HOST --port $LLAMA_PORT $API_FLAG \
  -ngl 0 -t $THREADS -tb $THREADS -c $TOTAL_CTX -np $PARALLEL \
  -fa on $BATCH_FLAGS \
  --cache-ram $CACHE_RAM --ctx-checkpoints-interval 512 \
  -ctk q8_0 -ctv q8_0 \
  $MEM_FLAGS \
  -ser $SER \
  $SPEC_FLAGS \
  $REASONING_FLAGS
Restart=always
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

if [ "$WITH_WEBUI" = "1" ]; then
  rm -rf "$INSTALL_DIR/webui" "$INSTALL_DIR/assets"
  cp -r "$SCRIPT_DIR/webui" "$INSTALL_DIR/webui"
  mkdir -p "$INSTALL_DIR/assets"
  cp "$SCRIPT_DIR/assets/qwen4-cpu-mark.svg" "$SCRIPT_DIR/assets/how-it-works.png" "$INSTALL_DIR/assets/"
  WEBUI_KEY_ENV=""
  if [ -n "$API_KEY" ]; then
    WEBUI_KEY_ENV="Environment=\"QWEN4_API_KEY=$API_KEY\""
  fi
  cat > /etc/systemd/system/qwen4-webui.service << EOF
[Unit]
Description=qwen4-cpu Web Chat (Live tok/s + Local Web Search)
After=qwen4.service
Wants=qwen4.service

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
$WEBUI_KEY_ENV
ExecStart=/usr/bin/python3 $INSTALL_DIR/webui/server.py \
  --host 0.0.0.0 --port $PORT \
  --backend http://127.0.0.1:$LLAMA_PORT \
  --model qwen4-35b-a3b --ctx-size $CTX
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable qwen4.service qwen4-webui.service
  systemctl restart qwen4.service
  systemctl restart qwen4-webui.service
  echo "Deployed! Web Chat + OpenAI API listening on http://0.0.0.0:$PORT (model: qwen4-35b-a3b)"
else
  systemctl disable --now qwen4-webui.service 2>/dev/null || true
  rm -f /etc/systemd/system/qwen4-webui.service
  systemctl daemon-reload
  systemctl enable qwen4.service
  systemctl restart qwen4.service
  echo "Deployed! OpenAI API listening on http://0.0.0.0:$PORT (model: qwen4-35b-a3b)"
fi
