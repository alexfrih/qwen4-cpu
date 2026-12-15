#!/usr/bin/env bash
# qwen4-cpu zero-friction cross-platform installer (Linux x86_64 prebuilt AVX2/AVX2+VNNI/AVX-512, macOS ARM64, WSL2)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash -s -- --port 8080 --api-key sk-change-me
set -euo pipefail

REPO_SLUG="${QWEN4_REPO:-alexfrih/qwen4-cpu}"
RELEASE_TAG="${QWEN4_RELEASE:-v1.2.0}"
HF_MODEL_REPO="${QWEN4_HF_REPO:-alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF}"
HF_NGRAM_REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"

HOST="${QWEN4_HOST:-}"
PORT="${QWEN4_PORT:-8080}"
BACKEND_PORT="${QWEN4_BACKEND_PORT:-8081}"
API_KEY="${QWEN4_API_KEY:-}"
VARIANT="${QWEN4_VARIANT:-base}"
FULL_VOCAB="${QWEN4_FULL_VOCAB:-0}"
CODE_VOCAB="${QWEN4_CODE_VOCAB:-0}"
PARALLEL="${QWEN4_PARALLEL:-1}"
DRAFT_MODEL="${QWEN4_DRAFT_MODEL:-}"
DFLASH_N_MAX="${QWEN4_DFLASH_N_MAX:-4}"
DFLASH_P_MIN="${QWEN4_DFLASH_P_MIN:-0.35}"
SPEC_AUTOTUNE="${QWEN4_SPEC_AUTOTUNE:-0}"
LOW_RAM="${QWEN4_LOW_RAM:-auto}"
SYSTEM_INSTALL="0"
NO_START="0"
SKIP_WEIGHTS="${QWEN4_SKIP_WEIGHTS:-0}"
NO_REASONING="${QWEN4_NO_REASONING:-0}"
INSTALL_DIR="${QWEN4_DIR:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --backend-port) BACKEND_PORT="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --full-vocab) FULL_VOCAB="1"; shift ;;
    --code-vocab) CODE_VOCAB="1"; shift ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --draft-model) DRAFT_MODEL="$2"; shift 2 ;;
    --dflash-n-max) DFLASH_N_MAX="$2"; shift 2 ;;
    --dflash-p-min) DFLASH_P_MIN="$2"; shift 2 ;;
    --spec-autotune) SPEC_AUTOTUNE="1"; shift ;;
    --low-ram) LOW_RAM="1"; shift ;;
    --system) SYSTEM_INSTALL="1"; shift ;;
    --no-start) NO_START="1"; shift ;;
    --skip-weights) SKIP_WEIGHTS="1"; shift ;;
    --no-reasoning) NO_REASONING="1"; shift ;;
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    -h|--help)
      cat <<'HELP'
qwen4-cpu zero-friction installer (pure CPU, 0 GPU)

Options:
  --host ADDR         Bind host for Web Chat + API (default: 127.0.0.1 local, 0.0.0.0 with --system)
  --port PORT         Web Chat + OpenAI API port (default: 8080)
  --backend-port PORT Internal llama-server port (default: 8081)
  --api-key KEY       Optional Bearer API key
  --variant NAME      Model weights: base (Qwen4-35B-A3B) or swift (Swift-Qwen4-35B-A3B, -57% tokens on coding)
  --full-vocab        Use all 248,320 tokens (CJK/Arabic/Emoji; ~10% slower)
  --code-vocab        Use compact 96k English/code/FR target shortlist (~108 MiB vs 156 MiB Latin-Pure)
  --parallel N        Concurrent decode slots (-np N); >1 enables batched multi-user decode (omits speculation)
  --draft-model PATH  Optional DFlash/DFlash2 GGUF draft model (single-slot opt-in)
  --dflash-n-max N    Max DFlash/DFlash2 draft block size (default: 4)
  --dflash-p-min F    DFlash2 confidence early-stop threshold (0 disables, default: 0.35)
  --spec-autotune     Enable single-stage MTP dynamic autotuning (useful at 12k+ long context)
  --low-ram           Force 8 GB RAM mode (mmap experts on NVMe, 0 swap)
  --no-reasoning      Disable thinking (-rea off). Prefer this for coding agents / tool APIs
  --system            Install to /opt/qwen4 with systemd services (requires root)
  --dir PATH          Custom install directory (default: ~/.local/share/qwen4-cpu)
  --no-start          Install & download weights without starting the server
  --skip-weights      Install engine & Web Chat only (skip 34 GiB GGUF download)
HELP
      exit 0
      ;;
    *) echo "[qwen4] Unknown option: $1" >&2; exit 1 ;;
  esac
done

case "$VARIANT" in
  base)  MODEL_PREFIX="Qwen4" ;;
  swift) MODEL_PREFIX="Swift-Qwen4" ;;
  *) echo "[qwen4] ERROR: Unknown --variant '$VARIANT' (expected: base or swift)" >&2; exit 1 ;;
esac
if ! [[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  echo "[qwen4] ERROR: --parallel must be a positive integer (got '$PARALLEL')" >&2
  exit 1
fi
if [[ -n "$DRAFT_MODEL" ]]; then
  if [[ ! -f "$DRAFT_MODEL" ]]; then
    echo "[qwen4] ERROR: --draft-model file not found: $DRAFT_MODEL" >&2
    exit 1
  fi
  DRAFT_MODEL="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$DRAFT_MODEL")"
fi
SHARD1_NAME="${MODEL_PREFIX}-GSQ3-HCQ5-F32R-00001-of-00002.gguf"
SHARD2_NAME="${MODEL_PREFIX}-GSQ3-HCQ5-F32R-00002-of-00002.gguf"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ -z "$INSTALL_DIR" ]]; then
  if [[ "$SYSTEM_INSTALL" = "1" || "$(id -u)" = "0" ]]; then
    INSTALL_DIR="/opt/qwen4"
  else
    INSTALL_DIR="${HOME:-/root}/.local/share/qwen4-cpu"
  fi
fi

if [[ -z "$HOST" ]]; then
  if [[ "$SYSTEM_INSTALL" = "1" ]]; then
    HOST="0.0.0.0"
  else
    HOST="127.0.0.1"
  fi
fi

for cmd in curl python3 tar; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[qwen4] ERROR: '$cmd' is required. Please install it first." >&2
    exit 1
  fi
done

mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/models" "$INSTALL_DIR/webui" "$INSTALL_DIR/assets" "$INSTALL_DIR/scripts"

# Detect RAM (GiB), CPU ISA (strict x86-64-v4 + VNNI + VBMI for AVX-512, else AVX2+VNNI, else AVX2), and thread count
RAM_GB="16"
ISA="avx2"
CORES="4"
if [[ "$OS" = "Linux" ]]; then
  RAM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 16777216)"
  RAM_GB="$(( RAM_KB / 1048576 ))"
  CORES="$(nproc 2>/dev/null || echo 4)"
  if grep -qE '\bavx512f\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx512bw\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx512dq\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx512vl\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx512_?vnni\b' /proc/cpuinfo 2>/dev/null && \
     grep -qE '\bavx512_?vbmi\b' /proc/cpuinfo 2>/dev/null; then
    ISA="avx512"
  elif grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null && \
       grep -qE '\bavx_?vnni\b' /proc/cpuinfo 2>/dev/null; then
    ISA="avx2-vnni"
  fi
  # Prebuilt avx2-vnni binaries were introduced in v1.2.0; fall back to avx2 on older pinned releases
  if [[ "$ISA" = "avx2-vnni" && ( "$RELEASE_TAG" = "v1.0.0" || "$RELEASE_TAG" = "v1.1.0" ) ]]; then
    ISA="avx2"
  fi
elif [[ "$OS" = "Darwin" ]]; then
  RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)"
  RAM_GB="$(( RAM_BYTES / 1073741824 ))"
  CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
  ISA="arm64"
fi

if [[ "$LOW_RAM" = "auto" ]]; then
  # <=14 GiB Linux/WSL2 or <=16 GiB macOS unified RAM uses Low-RAM (-dple -dexp) cleanly without OOM/swap
  if [[ "$RAM_GB" -lt 15 ]] || [[ "$OS" = "Darwin" && "$RAM_GB" -lt 20 ]]; then
    LOW_RAM="1"
  else
    LOW_RAM="0"
  fi
fi

gh_fetch_archive() {
  local out_file="$1"
  if [[ -n "${QWEN4_LOCAL_REPO:-}" && -d "${QWEN4_LOCAL_REPO}" ]]; then
    tar -czf "$out_file" -C "$(dirname "$QWEN4_LOCAL_REPO")" "$(basename "$QWEN4_LOCAL_REPO")"
    return 0
  fi
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/${REPO_SLUG}/tarball/main" -o "$out_file"
  else
    curl -fsSL "https://github.com/${REPO_SLUG}/archive/refs/heads/main.tar.gz" -o "$out_file"
  fi
}

gh_fetch_release_asset() {
  local asset_name="$1"
  local out_file="$2"
  if [[ -n "${QWEN4_LOCAL_BINS:-}" && -f "${QWEN4_LOCAL_BINS}/${asset_name}" ]]; then
    cp "${QWEN4_LOCAL_BINS}/${asset_name}" "$out_file"
    return 0
  fi
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    local asset_url
    asset_url="$(python3 - "$REPO_SLUG" "$RELEASE_TAG" "$asset_name" <<'PY'
import json, os, sys, urllib.request
slug, tag, name = sys.argv[1:4]
req = urllib.request.Request(
    f"https://api.github.com/repos/{slug}/releases/tags/{tag}",
    headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    rel = json.loads(r.read())
for a in rel.get("assets", []):
    if a.get("name") == name:
        print(a["url"])
        sys.exit(0)
sys.exit(1)
PY
)"
    curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/octet-stream" "$asset_url" -o "$out_file"
  else
    curl -fsSL "https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/${asset_name}" -o "$out_file"
  fi
}

echo ""
echo "  qwen4-cpu · Zero-Friction Pure-CPU Installer"
echo "  ---------------------------------------------------"
echo "  OS / Arch   : ${OS} / ${ARCH} (${ISA})"
echo "  CPU / RAM   : ${CORES} threads / ${RAM_GB} GiB RAM"
echo "  Install dir : ${INSTALL_DIR}"
echo "  Variant     : ${VARIANT} (${SHARD1_NAME})"
echo "  Mode        : $( [[ "$LOW_RAM" = "1" ]] && echo "8 GB Low-RAM (mmap NVMe, 0 swap)" || echo "Full RAM (GSQ3-HCQ5-F32R, 13.2 GiB)" )"
echo "  ---------------------------------------------------"
echo ""

# 1. Fetch Web Chat, assets, CLI, and patches from GitHub tarball (no git required)
echo "[1/4] Downloading qwen4-cpu app bundle..."
TMP_TAR="$(mktemp -d)"
trap 'rm -rf "$TMP_TAR"' EXIT
gh_fetch_archive "$TMP_TAR/repo.tar.gz"
tar -xzf "$TMP_TAR/repo.tar.gz" -C "$TMP_TAR"
REPO_SRC="$(find "$TMP_TAR" -mindepth 1 -maxdepth 1 -type d | head -n1)"
cp -a "$REPO_SRC/webui/." "$INSTALL_DIR/webui/"
cp -a "$REPO_SRC/assets/qwen4-cpu-mark.svg" "$REPO_SRC/assets/how-it-works.png" "$INSTALL_DIR/assets/"
cp -a "$REPO_SRC/scripts/make_shortlist.py" "$INSTALL_DIR/scripts/make_shortlist.py"
cp -a "$REPO_SRC/qwen4" "$INSTALL_DIR/qwen4.new.$$"
chmod +x "$INSTALL_DIR/qwen4.new.$$"
mv -f "$INSTALL_DIR/qwen4.new.$$" "$INSTALL_DIR/qwen4"

# 2. Fetch prebuilt binary on Linux x86_64 (SHA-256 verified + atomic stage/rename avoids ETXTBSY on live upgrade) or build on macOS ARM64
verify_sha256() {
  local file="$1"
  local asset="$2"
  local expected=""
  if [[ "$RELEASE_TAG" = "v1.2.0" ]]; then
    case "$asset" in
      qwen4-server-linux-x86_64-avx2)      expected="c7c6ac7dd76f631ab9b23251724a20d7db5c5fa78d029f2d668e785784842c3d" ;;
      qwen4-server-linux-x86_64-avx2-vnni) expected="52c5a7146accb3cc3daffa36b03a24457f2f38cc052539f6e5c2133b8149b1a8" ;;
      qwen4-server-linux-x86_64-avx512)    expected="db08959064b81dd5eb5b4386e436f037107272eb8c65c36a98ce8f93ba2e2734" ;;
      qwen4-cli-linux-x86_64-avx2)         expected="1bf6f8c8a59e60fbb21a715a63fffddc9ff5b16e4e145da6ababbf14745af6a1" ;;
      qwen4-cli-linux-x86_64-avx2-vnni)    expected="cc3ee34936da7ddd84c2e8bca3768906d0bb11b5fd0ebde722f8cbe35429e38a" ;;
      qwen4-cli-linux-x86_64-avx512)       expected="ad4088bcea42a04bfa3ca21af45bb393b83f72c4ef578a54a5f286f4ac1dac3b" ;;
      *) return 0 ;;
    esac
  elif [[ "$RELEASE_TAG" = "v1.1.0" ]]; then
    case "$asset" in
      qwen4-server-linux-x86_64-avx2)   expected="df72d66e85363e27367275583184496ac0609360f4a9295c125f3674a5710cd9" ;;
      qwen4-server-linux-x86_64-avx512) expected="a2f5de8da1864da6ee8c36e4eb350ec8f9d1fc8d1787378b05a112d5603b5f80" ;;
      qwen4-cli-linux-x86_64-avx2)      expected="327ed8c704db8771f238847067526771f0cf872603cd77d2b31fc237ff1afedc" ;;
      qwen4-cli-linux-x86_64-avx512)    expected="d10e45d71af1b3b7513de37ba9529d61588b385a21650e4979d164121cfaa574" ;;
      *) return 0 ;;
    esac
  elif [[ "$RELEASE_TAG" = "v1.0.0" ]]; then
    case "$asset" in
      qwen4-server-linux-x86_64-avx2)   expected="b864b0bf1513cef41be4a2859970b4b2d8dc24e1feafa89d53489d5d4dc003b5" ;;
      qwen4-server-linux-x86_64-avx512) expected="62699630456a95560f749bf00c98ad64999e853cf8af8fd536b148ebf57b9983" ;;
      qwen4-cli-linux-x86_64-avx2)      expected="b5a8602a51c6e5f5488e5f1d16a4e93ecfda66a4dde2cb84ef30b99b06897883" ;;
      qwen4-cli-linux-x86_64-avx512)    expected="619a410bcbe6b665d7bd37d7430d9e85288299c6f008454f7db6e3e93202afd3" ;;
      *) return 0 ;;
    esac
  else
    return 0
  fi
  local actual
  actual="$(python3 -c 'import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda:f.read(1<<20),b"")]; print(h.hexdigest())' "$file")"
  if [[ "$actual" != "$expected" ]]; then
    echo "[qwen4] ERROR: SHA-256 mismatch for ${asset} (got ${actual}, expected ${expected})" >&2
    rm -f "$file"
    exit 1
  fi
}

echo "[2/4] Installing pure-CPU inference engine (${OS} ${ARCH} ${ISA})..."
if [[ "$OS" = "Linux" && "$ARCH" = "x86_64" ]]; then
  SRV_TMP="$INSTALL_DIR/bin/llama-server.new.$$"
  CLI_TMP="$INSTALL_DIR/bin/llama-cli.new.$$"
  gh_fetch_release_asset "qwen4-server-linux-x86_64-${ISA}" "$SRV_TMP"
  verify_sha256 "$SRV_TMP" "qwen4-server-linux-x86_64-${ISA}"
  chmod +x "$SRV_TMP"

  # Ensure OpenMP runtime (libgomp) is available on minimal Linux images
  if command -v ldd >/dev/null 2>&1 && ldd "$SRV_TMP" 2>/dev/null | grep -q "libgomp.so.1 => not found"; then
    if [[ "$(id -u)" = "0" ]] && command -v apt-get >/dev/null 2>&1; then
      echo "[qwen4] Installing missing libgomp1 runtime..."
      DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgomp1 >/dev/null
    else
      rm -f "$SRV_TMP"
      echo "[qwen4] ERROR: libgomp.so.1 is missing. Install it once (e.g. 'sudo apt-get install -y libgomp1' or 'sudo dnf install -y libgomp') and re-run." >&2
      exit 1
    fi
  fi

  "$SRV_TMP" --version >/dev/null 2>&1 || {
    rm -f "$SRV_TMP"
    echo "[qwen4] ERROR: Prebuilt binary check failed on this host." >&2
    exit 1
  }
  mv -f "$SRV_TMP" "$INSTALL_DIR/bin/llama-server"

  if gh_fetch_release_asset "qwen4-cli-linux-x86_64-${ISA}" "$CLI_TMP" 2>/dev/null; then
    verify_sha256 "$CLI_TMP" "qwen4-cli-linux-x86_64-${ISA}"
    chmod +x "$CLI_TMP"
    mv -f "$CLI_TMP" "$INSTALL_DIR/bin/llama-cli"
  else
    rm -f "$CLI_TMP"
  fi
elif [[ "$OS" = "Darwin" && "$ARCH" = "arm64" ]]; then
  if ! command -v cmake >/dev/null 2>&1; then
    echo "[qwen4] On macOS Apple Silicon, install cmake once ('brew install cmake') and re-run."
    exit 1
  fi
  echo "[qwen4] Building native Apple Silicon pure-CPU engine (~90-150s)..."
  IK_COMMIT="${QWEN4_IK_COMMIT:-7d93f1eef231b2380844ebb5ea7ff73e5af6ef8c}"
  mkdir -p "$INSTALL_DIR/src"
  if [[ ! -f "$INSTALL_DIR/src/ik_llama.cpp/.qwen4_extracted_${IK_COMMIT}" ]]; then
    mkdir -p "$TMP_TAR/ik_llama_src"
    curl -fsSL "https://github.com/ikawrakow/ik_llama.cpp/archive/${IK_COMMIT}.tar.gz" \
      | tar -xz --strip-components=1 -C "$TMP_TAR/ik_llama_src"
    touch "$TMP_TAR/ik_llama_src/.qwen4_extracted_${IK_COMMIT}"
    rm -rf "$INSTALL_DIR/src/ik_llama.cpp"
    mv "$TMP_TAR/ik_llama_src" "$INSTALL_DIR/src/ik_llama.cpp"
  fi
  python3 "$REPO_SRC/patches/patch_ik_llama.py" "$INSTALL_DIR/src/ik_llama.cpp"
  cmake -S "$INSTALL_DIR/src/ik_llama.cpp" -B "$INSTALL_DIR/src/ik_llama.cpp/build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_METAL=OFF >/dev/null
  cmake --build "$INSTALL_DIR/src/ik_llama.cpp/build" -j "$CORES" --target llama-server llama-cli
  cp "$INSTALL_DIR/src/ik_llama.cpp/build/bin/llama-server" "$INSTALL_DIR/bin/llama-server.new.$$"
  cp "$INSTALL_DIR/src/ik_llama.cpp/build/bin/llama-cli" "$INSTALL_DIR/bin/llama-cli.new.$$"
  chmod +x "$INSTALL_DIR/bin/llama-server.new.$$" "$INSTALL_DIR/bin/llama-cli.new.$$"
  mv -f "$INSTALL_DIR/bin/llama-server.new.$$" "$INSTALL_DIR/bin/llama-server"
  mv -f "$INSTALL_DIR/bin/llama-cli.new.$$" "$INSTALL_DIR/bin/llama-cli"
else
  echo "[qwen4] Prebuilt binaries target Linux x86_64 (and auto-build supports macOS arm64)."
  echo "[qwen4] For ${OS}/${ARCH}, build natively from source:"
  echo "        git clone https://github.com/${REPO_SLUG}.git && cd qwen4-cpu && sudo bash scripts/deploy_vps.sh"
  exit 1
fi
rm -rf "$TMP_TAR"

# 3. Download pre-converted GSQ3-HCQ5-F32R (13.16 GiB) + shortlists + ngram table (20.27 GiB)
if [[ "$SKIP_WEIGHTS" = "1" ]]; then
  echo "[3/4] Skipping weight download (--skip-weights)."
else
  echo "[3/4] Downloading pre-converted ${MODEL_PREFIX}-GSQ3-HCQ5-F32R (13.2 GiB) + n-gram table (20.3 GiB)..."
  python3 - "$INSTALL_DIR" "$HF_MODEL_REPO" "$HF_NGRAM_REPO" "$SHARD1_NAME" "$SHARD2_NAME" <<'PY'
import concurrent.futures, os, pathlib, sys, threading, time, urllib.request

install_dir = pathlib.Path(sys.argv[1])
hf_model = sys.argv[2]
hf_ngram = sys.argv[3]
shard1_name = sys.argv[4]
shard2_name = sys.argv[5]
models_dir = install_dir / "models"

SMALL_FILES = [
    (install_dir / "qwen4_sl_16k.bin", 65540, f"https://huggingface.co/{hf_model}/resolve/main/qwen4_sl_16k.bin"),
    (install_dir / "qwen4_sl_latin_pure.bin", 568836, f"https://huggingface.co/{hf_model}/resolve/main/qwen4_sl_latin_pure.bin"),
]
shard2 = models_dir / shard2_name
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
                print(f"  [reused] linked {shard2.name} -> {cand.name} (0 GiB re-download)", flush=True)
            except OSError as exc:
                if sibling_name == "Qwen4-35B-A3B-ngram-Q8_0.gguf":
                    os.replace(cand, shard2)
                else:
                    print(f"  [note] could not hard-link {cand.name} ({exc}); will download shard 2", flush=True)
            break

LARGE_FILES = [
    (models_dir / shard1_name,
     f"https://huggingface.co/{hf_model}/resolve/main/{shard1_name}"),
    (shard2,
     f"https://huggingface.co/{hf_ngram}/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
]

for dest, min_sz, url in SMALL_FILES:
    if dest.exists() and dest.stat().st_size >= min_sz:
        continue
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-cpu-installer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    if len(data) < min_sz:
        raise IOError(f"short shortlist read for {dest.name}: {len(data)} < {min_sz}")
    tmp.write_bytes(data)
    os.replace(tmp, dest)

def download_parallel(dest: pathlib.Path, url: str, workers: int = 12):
    # Offline-safe: dest is only created via atomic os.replace() once all bytes succeed
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / (1024**3):.2f} GiB)", flush=True)
        return
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "qwen4-cpu-installer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        size = int(r.headers["Content-Length"])
        final_url = r.geturl()
    if dest.exists() and dest.stat().st_size == size:
        print(f"  [cached] {dest.name} ({size / (1024**3):.2f} GiB)", flush=True)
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
        print(f"  [resume] {dest.name}: resuming from {done / (1024**3):.2f}/{size / (1024**3):.2f} GiB", flush=True)

    t0 = time.monotonic()
    last_print = 0.0
    log_lock = threading.Lock()

    def fetch(rng):
        s, e = rng
        target_url = final_url
        for attempt in range(5):
            try:
                r_req = urllib.request.Request(target_url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "qwen4-cpu-installer/1.0"})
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
            if now - last_print >= 2.0 or done == size:
                dt = max(0.1, now - t0)
                mb_s = (done / 1e6) / dt
                pct = (done * 100.0) / size
                print(f"  [dl] {dest.name}: {pct:5.1f}% ({done / (1024**3):.2f}/{size / (1024**3):.2f} GiB · {mb_s:.1f} MB/s)", flush=True)
                last_print = now
    os.replace(tmp, dest)
    done_log.unlink(missing_ok=True)

for dest, url in LARGE_FILES:
    download_parallel(dest, url)
PY
fi

# 4. Install convenient CLI wrapper (~/.local/bin/qwen4, /opt/homebrew/bin/qwen4 on macOS, or /usr/local/bin/qwen4)
echo "[4/4] Installing launcher..."
if [[ "$SYSTEM_INSTALL" = "1" || "$(id -u)" = "0" ]]; then
  BIN_LINK_DIR="/usr/local/bin"
elif [[ "$OS" = "Darwin" && -d "/opt/homebrew/bin" && -w "/opt/homebrew/bin" ]]; then
  BIN_LINK_DIR="/opt/homebrew/bin"
else
  BIN_LINK_DIR="${HOME:-/root}/.local/bin"
fi
mkdir -p "$BIN_LINK_DIR"
ln -sf "$INSTALL_DIR/qwen4" "$BIN_LINK_DIR/qwen4"

if [[ "$SYSTEM_INSTALL" = "1" && "$OS" = "Linux" && "$(id -u)" = "0" && -d /etc/systemd/system ]]; then
  MEM_FLAGS="-dple -rtr --no-mmap"
  CTX="32768"
  BATCH_FLAGS="-b 2048 -ub 1024"
  # 4096 MiB is a prefix-cache cap, not an allocation. 512 MiB cannot hold a ~69k-token
  # agent prompt (~800 MiB q8_0 KV) and is tight even for the 32k default (~550 MiB KV).
  CACHE_RAM="4096"
  if [[ "$LOW_RAM" = "1" ]]; then
    MEM_FLAGS="-dple -dexp"
    CTX="$( [[ "$PARALLEL" -gt 1 ]] && echo 4096 || echo 8192 )"
    BATCH_FLAGS="-b 512 -ub 512"
    CACHE_RAM="128"
  elif [[ "$RAM_GB" -lt 22 ]]; then
    CTX="$( [[ "$PARALLEL" -gt 1 ]] && echo 4096 || echo 8192 )"
    BATCH_FLAGS="-b 512 -ub 512"
    CACHE_RAM="128"
  elif [[ "$PARALLEL" -gt 1 ]]; then
    CTX="8192"
  fi
  TOTAL_CTX="$(( CTX * PARALLEL ))"
  if [[ "$TOTAL_CTX" -ge 65536 ]] && [[ "$CACHE_RAM" -lt 4096 ]]; then
    CACHE_RAM="4096"
  fi
  REASONING_FLAGS="--jinja --reasoning auto --reasoning-format deepseek --reasoning-effort low --reasoning-budget 768"
  if [[ "$NO_REASONING" = "1" ]]; then
    REASONING_FLAGS="--jinja -rea off"
  fi
  TGT_ENV="Environment=\"QWEN4_SHORTLIST_FILE=${INSTALL_DIR}/qwen4_sl_latin_pure.bin\""
  if [[ "$FULL_VOCAB" = "1" ]]; then
    TGT_ENV="# Full vocabulary enabled"
  elif [[ "$CODE_VOCAB" = "1" ]]; then
    if [[ ! -f "${INSTALL_DIR}/qwen4_sl_code_96k.bin" && -f "${INSTALL_DIR}/scripts/make_shortlist.py" ]]; then
      python3 "${INSTALL_DIR}/scripts/make_shortlist.py" --mode code --size 98304 \
        --tiktoken "${INSTALL_DIR}/tiktoken.model" --output "${INSTALL_DIR}/qwen4_sl_code_96k.bin" || true
    fi
    [[ -f "${INSTALL_DIR}/qwen4_sl_code_96k.bin" ]] && TGT_ENV="Environment=\"QWEN4_SHORTLIST_FILE=${INSTALL_DIR}/qwen4_sl_code_96k.bin\""
  fi
  SPEC_FLAGS="--spec-type suffix:n_max=8 --spec-type mtp:n_max=4,p_min=0.50"
  if [[ "$PARALLEL" -gt 1 ]]; then
    if [[ -n "$DRAFT_MODEL" || "$SPEC_AUTOTUNE" = "1" ]]; then
      echo "[qwen4] NOTE: disabling speculative decoding (--draft-model/--spec-autotune) because --parallel ${PARALLEL} uses batched multi-slot decode"
    fi
    SPEC_FLAGS=""
  elif [[ -n "$DRAFT_MODEL" ]]; then
    if [[ "$DFLASH_P_MIN" != "0" && "$DFLASH_P_MIN" != "0.0" ]]; then
      SPEC_FLAGS="--model-draft \"${DRAFT_MODEL}\" --spec-type dflash:n_max=${DFLASH_N_MAX},p_min=${DFLASH_P_MIN}"
    else
      SPEC_FLAGS="--model-draft \"${DRAFT_MODEL}\" --spec-type dflash:n_max=${DFLASH_N_MAX}"
    fi
    [[ "$SPEC_AUTOTUNE" = "1" ]] && SPEC_FLAGS="${SPEC_FLAGS} --spec-autotune"
  elif [[ "$SPEC_AUTOTUNE" = "1" ]]; then
    SPEC_FLAGS="--spec-type mtp:n_max=4,p_min=0.50 --spec-autotune"
  fi
  API_FLAG=""
  WEB_ENV_FILE=""
  if [[ -n "$API_KEY" ]]; then
    (umask 077; printf '%s\n' "$API_KEY" > "${INSTALL_DIR}/.api_key"; printf 'QWEN4_API_KEY=%s\n' "$API_KEY" > "${INSTALL_DIR}/.webui.env")
    API_FLAG="--api-key-file ${INSTALL_DIR}/.api_key"
    WEB_ENV_FILE="EnvironmentFile=${INSTALL_DIR}/.webui.env"
  else
    rm -f "${INSTALL_DIR}/.api_key" "${INSTALL_DIR}/.webui.env"
  fi

  cat > /etc/systemd/system/qwen4.service <<EOF
[Unit]
Description=qwen4-cpu Qwen4-35B-A3B (pure CPU)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
${TGT_ENV}
Environment="QWEN4_DRAFT_SHORTLIST_FILE=${INSTALL_DIR}/qwen4_sl_16k.bin"
Environment="QWEN4_MTP_K=2"
Environment="GOMP_SPINCOUNT=300000"
Environment="OMP_WAIT_POLICY=ACTIVE"
Environment="OMP_PROC_BIND=close"
Environment="CUDA_VISIBLE_DEVICES="
ExecStart=${INSTALL_DIR}/bin/llama-server \
  -m ${INSTALL_DIR}/models/${SHARD1_NAME} \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port ${BACKEND_PORT} ${API_FLAG} \
  -ngl 0 -t ${CORES} -tb ${CORES} -c ${TOTAL_CTX} -np ${PARALLEL} \
  -fa on ${BATCH_FLAGS} \
  --cache-ram ${CACHE_RAM} --ctx-checkpoints-interval 512 \
  -ctk q8_0 -ctv q8_0 \
  ${MEM_FLAGS} \
  -ser 4,0.40 \
  ${SPEC_FLAGS} \
  ${REASONING_FLAGS}
Restart=always
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

  cat > /etc/systemd/system/qwen4-webui.service <<EOF
[Unit]
Description=qwen4-cpu Web Chat + Local Web Search
After=network-online.target qwen4.service
Wants=qwen4.service

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
${WEB_ENV_FILE}
ExecStart=/usr/bin/python3 ${INSTALL_DIR}/webui/server.py \
  --host ${HOST} --port ${PORT} \
  --backend http://127.0.0.1:${BACKEND_PORT} \
  --model qwen4-35b-a3b \
  --ctx-size ${CTX}
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

  systemctl daemon-reload
  systemctl enable qwen4.service qwen4-webui.service
  if [[ "$NO_START" = "0" ]]; then
    systemctl restart qwen4.service qwen4-webui.service
    echo ""
    echo "[qwen4] Ready! Open http://$(hostname -I | awk '{print $1}'):${PORT}"
  fi
  exit 0
fi

echo ""
echo "[qwen4] Installed cleanly to ${INSTALL_DIR}!"
if [[ ":${PATH:-}:" != *":${BIN_LINK_DIR}:"* ]]; then
  echo "[qwen4] Tip: add ${BIN_LINK_DIR} to your PATH to run 'qwen4' directly."
fi
if [[ "$NO_START" = "1" ]]; then
  echo "[qwen4] Launch anytime with: ${BIN_LINK_DIR}/qwen4 start --variant ${VARIANT} --host ${HOST} --port ${PORT} --open"
  exit 0
fi

START_ARGS=(start --variant "$VARIANT" --host "$HOST" --port "$PORT" --backend-port "$BACKEND_PORT")
[[ -n "$API_KEY" ]] && START_ARGS+=(--api-key "$API_KEY")
[[ "$LOW_RAM" = "1" ]] && START_ARGS+=(--low-ram)
[[ "$FULL_VOCAB" = "1" ]] && START_ARGS+=(--full-vocab)
[[ "$CODE_VOCAB" = "1" ]] && START_ARGS+=(--code-vocab)
[[ "$PARALLEL" -gt 1 ]] && START_ARGS+=(--parallel "$PARALLEL")
[[ -n "$DRAFT_MODEL" ]] && START_ARGS+=(--draft-model "$DRAFT_MODEL" --dflash-n-max "$DFLASH_N_MAX" --dflash-p-min "$DFLASH_P_MIN")
[[ "$SPEC_AUTOTUNE" = "1" ]] && START_ARGS+=(--spec-autotune)
[[ "$NO_REASONING" = "1" ]] && START_ARGS+=(--no-reasoning)
exec "$INSTALL_DIR/qwen4" "${START_ARGS[@]}"
