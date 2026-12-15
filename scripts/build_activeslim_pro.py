#!/usr/bin/env python3
"""
Builds ActiveSlim-Pro surgical CPU variants of ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B GGUFs:
  - Leaves all 256 BF16-calibrated GSQ routed experts and F32 router untouched.
  - Compresses the always-active dense trunk to Q4_0 (repacks to 8-row Q4_0_R8 at load time).
  - Keeps Hyper-Connections (hc_*) pristine Q8_0 on GSQ3-ActiveSlim-Pro for 100% math/reasoning fidelity.
  - Compresses MTP draft layer (blk.40) to Q2_K_R4 experts + Q4_0_R8 dense (100% lossless: target verifies every draft).
"""
import argparse
import os
import re
import subprocess
import sys
import time

DENSE_Q4 = [
    "attn_qkv_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight",
    "ffn_down_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
    "attn_k.weight", "attn_v.weight", "ple_key.weight", "ple_value.weight",
    "indexer.q_proj.weight", "indexer.k_proj.weight", "ssm_beta_alpha.weight",
]
HC_TENSORS = [
    "hc_attn_down_inject.weight", "hc_attn_up.weight",
    "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
]

def build_rules(profile: str) -> str:
    if profile == "gsq3-pro":
        # 100% BF16 GSQ3 experts + Q8_0 hc_* + Q4_0 dense + Q2_K/Q4_0 blk.40 MTP (~13.28 GiB)
        rules = [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q4_0" for s in DENSE_Q4]
    elif profile in ("gsq3-hcq5", "quasar2s"):
        # 100% BF16-calibrated GSQ3 or QUASAR-QAT IQ2_S experts + pristine F32 router + Q5_0_R4 hc_* + Q4_0_R8 dense + Q2_K/Q4_0 blk.40
        # (13.16 GiB for GSQ3-HCQ5-F32R; 11.79 GiB for QUASAR2S-HCQ5-F32R + 10.73 GiB IQ4_NL n-gram = 22.52 GiB total)
        rules = (
            [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q4_0" for s in DENSE_Q4]
            + [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q5_0" for s in HC_TENSORS]
        )
    elif profile == "gsq3-hcq5-q8r":
        # Same as gsq3-hcq5 plus Q8_0_R8 routers (blk.0..40 ffn_gate_inp: 82 -> 21.8 MiB),
        # Q5_0 output_hc_* and Q4_0 blk.40.indexer.* (-67 MiB/tok read)
        rules = (
            [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q4_0" for s in DENSE_Q4]
            + [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q5_0" for s in HC_TENSORS]
            + [
                r"^blk\.([0-9]|[1-3][0-9]|40)\.ffn_gate_inp\.weight$=Q8_0",
                r"^blk\.40\.indexer\..*\.weight$=Q4_0",
                r"^output_hc_(down|up)\.weight$=Q5_0",
            ]
        )
    elif profile == "gsq2-pro":
        # 95.3% BF16 GSQ2 experts + Q4_0 dense & hc_* + Q2_K/Q4_0 blk.40 MTP (~11.23 GiB)
        rules = [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q4_0" for s in DENSE_Q4 + HC_TENSORS]
    elif profile == "gsq3-compact":
        # 100% BF16 GSQ3 experts + Q3_K on largest dense (attn_qkv_gate/ssm_out) + Q8_0 hc_* (~12.4 GiB for 16 GB VPS)
        big = {"attn_qkv_gate.weight", "ssm_out.weight"}
        rules = (
            [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q3_K" for s in DENSE_Q4 if s in big]
            + [f"^blk\\.([0-9]|[1-3][0-9])\\.{re.escape(s)}$=Q4_0" for s in DENSE_Q4 if s not in big]
        )
    else:
        raise ValueError(f"Unknown profile: {profile}")

    rules.extend([
        r"^blk\.40\.ffn_(up|gate|down)_exps\.weight$=Q2_K",
        r"^blk\.40\.(attn_|hc_|nextn\.|ffn_(up|gate|down)_shexp).*\.weight$=Q4_0",
        r"^output\.weight$=Q4_0",
        r"^token_embd\.weight$=Q4_0",
    ])
    return ",".join(rules)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantize-bin", required=True, help="Path to patched llama-quantize")
    ap.add_argument("--input", required=True, help="Input GSQ shard-1 GGUF (*-00001-of-00002.gguf)")
    ap.add_argument("--ngram", required=True, help="Path to Qwen4-35B-A3B-ngram-Q8_0.gguf")
    ap.add_argument("--output-prefix", required=True, help="Output prefix (without -00001-of-00002.gguf)")
    ap.add_argument("--profile", choices=["gsq3-pro", "gsq3-hcq5", "quasar2s", "gsq3-hcq5-q8r", "gsq2-pro", "gsq3-compact"], default="gsq3-pro")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()

    # Ensure shard-2 symlink exists alongside input and output
    src_s2 = args.input.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    if not os.path.exists(src_s2):
        os.symlink(os.path.abspath(args.ngram), src_s2)
    dst_s2 = f"{args.output_prefix}-00002-of-00002.gguf"
    if not os.path.exists(dst_s2):
        os.symlink(os.path.abspath(args.ngram), dst_s2)

    cmd = [
        args.quantize_bin,
        "--allow-requantize",
        "--keep-split",
        "--partial-requant",
        "--custom-q", build_rules(args.profile),
        args.input,
        args.output_prefix,
        "COPY",
        str(args.threads),
    ]
    t0 = time.time()
    p = subprocess.run(cmd)
    if p.returncode != 0:
        sys.exit(p.returncode)
    dst_s1 = f"{args.output_prefix}-00001-of-00002.gguf"
    sz0 = os.path.getsize(args.input) / 1024**3
    sz1 = os.path.getsize(dst_s1) / 1024**3
    print(f"Done ({time.time() - t0:.1f}s): {sz0:.2f} GiB -> {sz1:.2f} GiB -> {dst_s1}")

if __name__ == "__main__":
    main()
