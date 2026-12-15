#!/usr/bin/env python3
"""
Patches ik_llama.cpp with 15 CPU-first optimizations for Qwen4-35B-A3B:
  1. Surgical COPY + --custom-q (with --imatrix support) in src/llama-quantize.cpp
     -> Builds ActiveSlim-Pro models in ~15-30s without touching the 256 GSQ experts.
  2. CPU Smart Expert Reduction (-ser min,thresh) + Watch Your Norms Token-alpha (arXiv:2612.13386):
     -> Re-enables ggml_top_k_thresh in src/llama-build-context.cpp
     -> Replaces O(256^2) bubble sort in ggml/src/ggml.c with O(k*256) partial top-k and preserves
        the un-thresholded top-k indices at [k..2k) so Token-alpha divides kept expert weights by
        the original training top-k probability sum (eliminating renormalization norm overshoot with
        zero extra sort; set QWEN4_SER_RENORM=1 to compare legacy renormalization).
  3. Linux 2 MB Transparent Huge Pages (MADV_HUGEPAGE) in ggml/src/ggml-backend.cpp
     -> Activates THP on >= 2 MiB CPU weight allocations (--no-mmap), slashing DTLB misses across 256 experts.
  4. Zero-pad AVX2/AVX-512 shortlist (src/graphs/qwen4_shortlist.h + src/llama.cpp):
     -> Pre-initializes 16k draft shortlist and optional target shortlist (142k Latin-Pure or 96k Code-Compact)
        BEFORE iqk_repack_tensor, releases unused full output.weight pages via MADV_DONTNEED when target
        shortlist is active, and eliminates ggml_pad copies via single-op resized map_custom1.
  5. Lossless fast-MTP expert cap (QWEN4_MTP_K in src/graphs/build_qwen4exp.cpp):
     -> Runs blk.40 draft layer with 2-4 experts instead of 8 (Target verifies every drafted token).
  6. Zero-barrier 1-token stack quantization + noop-skipping sibling MUL_MAT lookahead + 1-token MoE
     fast path + cache-line-padded sync state in ggml/src/ggml.c (~480 internal barriers removed/token).
  7. Repacking of 220 file-aliased paired tensors under -dple in src/llama.cpp:
     -> Copies attn_qkv_gate (405 MiB), ssm_beta_alpha (2.1 MiB), and hc_*_down_inject to
        anonymous RAM (2 MiB Huge Pages for >= 2 MiB buffers), frees old mmap pages via interior
        MADV_DONTNEED, and repacks to Q4_0_R8 / Q5_0_R4 / Q8_0_R8 (411 -> 631+ repacked tensors).
  8. Fused Hyper-Connections in src/graphs/build_qwen4exp.cpp:
     -> qwen4_hc_combine_cb (scalar sigmoid per row + AVX2/AVX-512 FMA) and fused scalar qwen4_hc_scale_silu_cb.
  9. AVX2 DeltaNet Pass 1 + fused non-temporal MTP rollback checkpointing in ggml/src/iqk/iqk_mul_mat.cpp:
     -> Vectorizes Pass 1 (v_prime + out_val) on AVX2+FMA, replaces 6-op bitwise clamp with min/max,
        and streams saved_steps directly from registers via _mm256_stream_ps / _mm512_stream_ps + _mm_sfence,
        eliminating ~180-300 MiB/step of RFO DRAM reads and L3 cache eviction during MTP verification.
 10. DFlash/DFlash2 16k Q4_0_R8 draft shortlist + p_min lattice confidence early-stop
     (src/graphs/build_dflash.cpp + common/speculative-dflash-impl.h):
     -> Wires QWEN4_DRAFT_SHORTLIST_FILE (18 MiB vs 272.8 MiB) into DFlash/DFlash2 output head so DFlash2
        works cleanly alongside target shortlists, and skips low-confidence lattice tail drafts when p_min > 0.
 11. AVX2+FMA register-tiled iqk_fused_delta_net_rows in ggml/src/iqk/iqk_mul_mat.cpp:
     -> Keeps kRows=32 Pass-1 accumulators and v_new in 8 YMM registers (zero L1 spill) and replaces
        6-op bitwise clamps with _mm256_max_ps/_mm256_min_ps during prefill (n_tokens >= 32 on AVX2).
 12. CPU Qwen4 long-context indexer crash fix (ik_llama.cpp #3105) in ggml/src/iqk/iqk_mul_mat.cpp:
     -> Handles pooled indexer keys whose length (ceil(n_kv/4)) is not a multiple of 32 when q->ne[2] < nth
        instead of returning false and triggering GGML_ABORT above ~2k context.
 13. NUMA affinity cpuset intersection fix (ik_llama.cpp #3171) in ggml/src/ggml.c:
     -> Intersects set_numa_thread_affinity() with caller g_state.numa.cpuset and restores it in
        clear_numa_thread_affinity() so numactl/taskset core pinning is preserved on multi-CCD EPYC.
 14. Configurable QSA sparse-gather crossover (QWEN4_QSA_RATIO) in src/graphs/build_qwen4exp.cpp.
 15. Fix tools + response_format json_schema mutual exclusion in common/chat-auto-parser-generator.cpp:
     -> When an agent sends both `tools` (tool_choice=auto) and `response_format: json_schema`,
        allow either valid tool calls OR a schema-conformant JSON reply instead of banning tool calls
        at the grammar sampler level (fixes 0-tool-call hallucination in structured-output agents).
"""
import pathlib
import sys

IK_DIR = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "./ik_llama.cpp")

def _read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8")


def _write(p: pathlib.Path, s: str) -> None:
    if p.exists() and p.read_text(encoding="utf-8") == s:
        return
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


# 1. src/llama-quantize.cpp: surgical COPY + --custom-q
q_cpp = IK_DIR / "src/llama-quantize.cpp"
qsrc = _read(q_cpp)
if "custom_copy_hit" not in qsrc:
    n1 = "        quantize &= !params->only_copy;"
    assert n1 in qsrc, "Missing only_copy anchor in llama-quantize.cpp"
    r1 = (
        "        quantize &= !params->only_copy;\n"
        "        bool custom_copy_hit = false;\n"
        "        ggml_type custom_copy_type = GGML_TYPE_COUNT;\n"
        "        if (params->only_copy && params->custom_quants && ggml_n_dims(tensor) >= 2 && name.find(\"_norm.weight\") == std::string::npos) {\n"
        "            using CustomQ = std::pair<std::string, ggml_type>;\n"
        "            auto& q_rules = *static_cast<const std::vector<CustomQ>*>(params->custom_quants);\n"
        "            for (auto& rule : q_rules) {\n"
        "                std::regex pattern(rule.first);\n"
        "                if (std::regex_search(name, pattern)) {\n"
        "                    custom_copy_hit = true;\n"
        "                    custom_copy_type = rule.second;\n"
        "                    quantize = true;\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "        }"
    )
    qsrc = qsrc.replace(n1, r1, 1)

    n2 = "            else if (ggml_is_quantized(default_type)) {\n                new_type = llama_tensor_get_type(qs, new_type, tensor, ftype);\n            }"
    assert n2 in qsrc, "Missing default_type anchor in llama-quantize.cpp"
    r2 = (
        "            else if (custom_copy_hit) {\n"
        "                new_type = custom_copy_type;\n"
        "            }\n"
        "            else if (ggml_is_quantized(default_type)) {\n"
        "                new_type = llama_tensor_get_type(qs, new_type, tensor, ftype);\n"
        "            }"
    )
    qsrc = qsrc.replace(n2, r2, 1)

    n3 = "            if (params->ffn_gate_inp_type == GGML_TYPE_COUNT || params->ffn_gate_inp_type == tensor->type) {\n                quantize = false;\n            }"
    if n3 in qsrc:
        qsrc = qsrc.replace(
            n3,
            "            if (!custom_copy_hit && (params->ffn_gate_inp_type == GGML_TYPE_COUNT || params->ffn_gate_inp_type == tensor->type)) {\n                quantize = false;\n            }",
            1,
        )

    n4 = "            else if (params->only_copy && tensor == output_tensor) {\n                new_type = tensor->type;\n            }"
    if n4 in qsrc:
        qsrc = qsrc.replace(
            n4,
            "            else if (params->only_copy && !custom_copy_hit && tensor == output_tensor) {\n                new_type = tensor->type;\n            }",
            1,
        )

    _write(q_cpp, qsrc)
    print("[1/9] Patched src/llama-quantize.cpp (surgical COPY + --custom-q)")

# 2A. src/llama-build-context.cpp: re-enable CPU Smart Expert Reduction (-ser) + Watch Your Norms Token-alpha (arXiv:2612.13386)
bc_cpp = IK_DIR / "src/llama-build-context.cpp"
bcsrc = _read(bc_cpp)
if "#include <cstdlib>" not in bcsrc and "#include <algorithm>" in bcsrc:
    bcsrc = bcsrc.replace("#include <algorithm>", "#include <algorithm>\n#include <cstdlib>", 1)
old_topk_block = (
    "    // select experts\n"
    "    if (selected_experts == nullptr) {\n"
    "        const bool grouped_routing = lctx.cparams.grouped_expert_routing &&\n"
    "                (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3);\n"
    "        if (grouped_routing && n_tokens > 0) {\n"
    "            auto& hparams = lctx.model.hparams;\n"
    "            selected_experts = ggml_grouped_topk(ctx, selection_probs, hparams.n_expert_groups, hparams.n_group_used, 2, n_expert_used);\n"
    "        } else {\n"
    "            //selected_experts = ggml_top_k_thresh(ctx, selection_probs, n_expert_used,\n"
    "            //        lctx.cparams.min_experts, lctx.cparams.thresh_experts); // [n_expert_used, n_tokens]\n"
    "            selected_experts = ggml_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]\n"
    "        }\n"
    "    }"
)
if old_topk_block in bcsrc:
    new_topk_block = (
        "    // select experts\n"
        "    bool ser_active = false;\n"
        "    if (selected_experts == nullptr) {\n"
        "        const bool grouped_routing = lctx.cparams.grouped_expert_routing &&\n"
        "                (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3);\n"
        "        const bool is_qwen4_mtp_layer = lctx.model.arch == LLM_ARCH_QWEN4EXP &&\n"
        "                lctx.model.hparams.nextn_predict_layers > 0 &&\n"
        "                il >= (int)(lctx.model.hparams.n_layer - lctx.model.hparams.nextn_predict_layers);\n"
        "        const char * mtp_k_env = is_qwen4_mtp_layer ? std::getenv(\"QWEN4_MTP_K\") : nullptr;\n"
        "        const int mtp_k_cap = (mtp_k_env && std::atoi(mtp_k_env) > 0) ? std::atoi(mtp_k_env) : 0;\n"
        "        if (grouped_routing && n_tokens > 0) {\n"
        "            auto& hparams = lctx.model.hparams;\n"
        "            selected_experts = ggml_grouped_topk(ctx, selection_probs, hparams.n_expert_groups, hparams.n_group_used, 2, n_expert_used);\n"
        "        } else if (mtp_k_cap > 0 && mtp_k_cap < n_expert_used) {\n"
        "            // Lossless fast-MTP draft cap with Token-alpha normalization over full training top-k\n"
        "            selected_experts = ggml_top_k_thresh(ctx, selection_probs, n_expert_used, mtp_k_cap, 1.01f);\n"
        "            ser_active = true;\n"
        "        } else if (lctx.cparams.min_experts > 0 && lctx.cparams.thresh_experts > 0.0f) {\n"
        "            selected_experts = ggml_top_k_thresh(ctx, selection_probs, n_expert_used,\n"
        "                    lctx.cparams.min_experts, lctx.cparams.thresh_experts);\n"
        "            ser_active = true;\n"
        "        } else {\n"
        "            selected_experts = ggml_top_k(ctx, selection_probs, n_expert_used);\n"
        "        }\n"
        "    }"
    )
    bcsrc = bcsrc.replace(old_topk_block, new_topk_block, 1)

    old_norm_sum = (
        "    if (norm_w) {\n"
        "        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);\n"
        "\n"
        "        ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]\n"
        "        cb(weights_sum, \"ffn_moe_weights_sum\", il);"
    )
    assert old_norm_sum in bcsrc, "Missing norm_w weights_sum anchor in llama-build-context.cpp"
    new_norm_sum = (
        "    if (norm_w) {\n"
        "        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);\n"
        "\n"
        "        ggml_tensor * weights_sum = nullptr;\n"
        "        const char * legacy_renorm = std::getenv(\"QWEN4_SER_RENORM\");\n"
        "        const bool use_token_alpha = ser_active &&\n"
        "                !(legacy_renorm && legacy_renorm[0] == '1') &&\n"
        "                selected_experts->view_src != nullptr &&\n"
        "                selected_experts->view_src->op == GGML_OP_ARGSORT_THRESH &&\n"
        "                n_expert >= 2 * n_expert_used;\n"
        "        if (use_token_alpha) {\n"
        "            // Watch Your Norms (arXiv:2612.13386) Token-alpha: divide surviving expert weights by the\n"
        "            // original training top-k probability sum instead of the surviving top-r sum (zero extra sort).\n"
        "            ggml_tensor * full_topk = nullptr;\n"
        "            if (gate_inp && gate_inp->buffer && ggml_backend_buffer_is_host(gate_inp->buffer)) {\n"
        "                full_topk = ggml_view_4d(ctx, selected_experts->view_src,\n"
        "                        n_expert_used, selected_experts->ne[1], selected_experts->ne[2], selected_experts->ne[3],\n"
        "                        selected_experts->nb[1], selected_experts->nb[2], selected_experts->nb[3],\n"
        "                        (size_t)n_expert_used * selected_experts->nb[0]);\n"
        "            } else {\n"
        "                full_topk = ggml_top_k(ctx, selection_probs, n_expert_used);\n"
        "            }\n"
        "            ggml_tensor * full_weights = ggml_get_rows(ctx,\n"
        "                    ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), full_topk);\n"
        "            full_weights = ggml_reshape_2d(ctx, full_weights, n_expert_used, n_tokens);\n"
        "            weights_sum = ggml_sum_rows(ctx, full_weights); // [1, n_tokens]\n"
        "        } else {\n"
        "            weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]\n"
        "        }\n"
        "        cb(weights_sum, \"ffn_moe_weights_sum\", il);"
    )
    bcsrc = bcsrc.replace(old_norm_sum, new_norm_sum, 1)
    _write(bc_cpp, bcsrc)
    print("[2a/15] Patched src/llama-build-context.cpp (CPU -ser + Watch Your Norms Token-alpha)")

# 2B. ggml/src/ggml.c: O(k*256) partial top-k selection + save un-thresholded top-k at [k..2k) for Token-alpha
ggml_c = IK_DIR / "ggml/src/ggml.c"
gsrc = _read(ggml_c)
old_tkt_create = (
    "    } else {\n"
    "        result = ggml_argsort_thresh(ctx, a, min_entries, thresh);\n"
    "    }"
)
if old_tkt_create in gsrc and "ggml_set_op_params_i32(result, 2, k);" not in gsrc:
    new_tkt_create = (
        "    } else {\n"
        "        result = ggml_argsort_thresh(ctx, a, min_entries, thresh);\n"
        "        ggml_set_op_params_i32(result, 2, k);\n"
        "    }"
    )
    gsrc = gsrc.replace(old_tkt_create, new_tkt_create, 1)

old_bub = (
    "    int min_entries = ggml_get_op_params_i32(dst, 0);\n"
    "    float thresh    = ggml_get_op_params_f32(dst, 1);\n"
    "\n"
    "    //if (ith == 0) printf(\"%s: min_entries = %d, thresh = %g\\n\", __func__, min_entries, (double)thresh);\n"
    "\n"
    "    for (int64_t i = ith; i < nr; i += nth) {\n"
    "        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);\n"
    "        const float * src_data = (float *)((char *) src0->data + i*nb01);\n"
    "\n"
    "        for (int64_t j = 0; j < ne0; j++) {\n"
    "            dst_data[j] = j;\n"
    "        }\n"
    "\n"
    "        // C doesn't have a functional sort, so we do a bubble sort instead\n"
    "        for (int64_t j = 0; j < ne0; j++) {\n"
    "            for (int64_t k = j + 1; k < ne0; k++) {\n"
    "                if (src_data[dst_data[j]] < src_data[dst_data[k]]) {\n"
    "                    int32_t tmp = dst_data[j];\n"
    "                    dst_data[j] = dst_data[k];\n"
    "                    dst_data[k] = tmp;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        float max_value = src_data[dst_data[0]];\n"
    "        //printf(\"Row %ld: max_value is %g, next is %g\\n\", i, (double)max_value, (double)src_data[dst_data[1]]);\n"
    "        for (int j = min_entries; j < ne0; ++j) {"
)
if old_bub in gsrc:
    new_bub = (
        "    int min_entries = ggml_get_op_params_i32(dst, 0);\n"
        "    float thresh    = ggml_get_op_params_f32(dst, 1);\n"
        "    int k_orig      = ggml_get_op_params_i32(dst, 2);\n"
        "    if (k_orig <= 0 || k_orig > ne0) k_orig = (int)(ne0 < 16 ? ne0 : 16);\n"
        "\n"
        "    for (int64_t i = ith; i < nr; i += nth) {\n"
        "        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);\n"
        "        const float * src_data = (float *)((char *) src0->data + i*nb01);\n"
        "\n"
        "        for (int64_t j = 0; j < ne0; j++) {\n"
        "            dst_data[j] = j;\n"
        "        }\n"
        "\n"
        "        // Fast partial top-k selection (32x faster than O(256^2) bubble sort for MoE k=8)\n"
        "        const int64_t n_lim = k_orig;\n"
        "        for (int64_t j = 0; j < n_lim; j++) {\n"
        "            int64_t best = j;\n"
        "            float best_v = src_data[dst_data[j]];\n"
        "            for (int64_t k = j + 1; k < ne0; k++) {\n"
        "                float v = src_data[dst_data[k]];\n"
        "                if (v > best_v) { best_v = v; best = k; }\n"
        "            }\n"
        "            if (best != j) {\n"
        "                int32_t tmp = dst_data[j];\n"
        "                dst_data[j] = dst_data[best];\n"
        "                dst_data[best] = tmp;\n"
        "            }\n"
        "        }\n"
        "        // Preserve un-thresholded top-k at [k_orig..2*k_orig) for Token-alpha denominator\n"
        "        if (ne0 >= 2 * n_lim) {\n"
        "            for (int64_t j = 0; j < n_lim; ++j) {\n"
        "                dst_data[n_lim + j] = dst_data[j];\n"
        "            }\n"
        "        }\n"
        "        float max_value = src_data[dst_data[0]];\n"
        "        for (int j = min_entries; j < n_lim; ++j) {"
    )
    _write(ggml_c, gsrc.replace(old_bub, new_bub, 1))
    print("[2b/15] Patched ggml/src/ggml.c (partial top-k + Token-alpha un-thresholded top-k save)")

# 3. ggml/src/ggml-backend.cpp: Linux 2 MB Transparent Huge Pages (MADV_HUGEPAGE)
be_cpp = IK_DIR / "ggml/src/ggml-backend.cpp"
besrc = _read(be_cpp)
if "MADV_HUGEPAGE" not in besrc:
    besrc = "#ifdef __linux__\n#include <sys/mman.h>\n#endif\n" + besrc
    old_alloc = (
        "    void * data = malloc(size); // TODO: use GGML_ALIGNED_MALLOC (move to ggml-impl.h)\n"
        "    if (data == NULL) {"
    )
    assert old_alloc in besrc, "Missing cpu alloc anchor in ggml-backend.cpp"
    new_alloc = (
        "    void * data = malloc(size);\n"
        "    if (data == NULL) {\n"
        "        fprintf(stderr, \"%s: failed to allocate buffer of size %zu\\n\", __func__, size);\n"
        "        return NULL;\n"
        "    }\n"
        "#if defined(__linux__) && defined(MADV_HUGEPAGE)\n"
        "    if (size >= (2u << 20)) {\n"
        "        uintptr_t p = ((uintptr_t)data + 4095u) & ~(uintptr_t)4095u;\n"
        "        size_t len = (size > (p - (uintptr_t)data)) ? (size - (p - (uintptr_t)data)) : 0;\n"
        "        if (len >= (2u << 20)) {\n"
        "            if (madvise((void *)p, len, MADV_HUGEPAGE) == 0 && size >= (64u << 20)) {\n"
        "                fprintf(stderr, \"[qwen4-thp] MADV_HUGEPAGE enabled on %.1f MiB CPU buffer\\n\", (double)size / 1048576.0);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#endif\n"
        "    if (false) {"
    )
    _write(be_cpp, besrc.replace(old_alloc, new_alloc, 1))
    print("[3/9] Patched ggml/src/ggml-backend.cpp (Linux 2 MB MADV_HUGEPAGE)")

# 4A. src/graphs/qwen4_shortlist.h: zero-pad AVX2/AVX-512 shortlist slots
sl_hdr = IK_DIR / "src/graphs/qwen4_shortlist.h"
_write(sl_hdr, r'''#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "iqk/iqk_quantize.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

struct qwen4_sl_slot {
    bool initialized = false;
    bool enabled = false;
    const ggml_tensor * orig_w = nullptr;
    int64_t n_vocab = 0;
    int64_t n_short = 0;
    std::vector<int32_t> ids;
    uint8_t * raw_buf = nullptr;
    ggml_backend_buffer_t cpu_buf = nullptr;
    ggml_tensor short_w{};
    std::mutex mtx;
};

inline qwen4_sl_slot & qwen4_sl_get_slot(bool is_draft) {
    static qwen4_sl_slot g_target;
    static qwen4_sl_slot g_draft;
    return is_draft ? g_draft : g_target;
}

inline void qwen4_sl_init_slot(ggml_tensor * output_w, bool is_draft) {
    const char * env_path = is_draft ? std::getenv("QWEN4_DRAFT_SHORTLIST_FILE") : std::getenv("QWEN4_SHORTLIST_FILE");
    if (!env_path || env_path[0] == '\0' || !output_w || !output_w->data) return;
    if (output_w->buffer && !ggml_backend_buffer_is_host(output_w->buffer)) return;

    auto & sl = qwen4_sl_get_slot(is_draft);
    std::lock_guard<std::mutex> lk(sl.mtx);
    if (sl.initialized && sl.orig_w == output_w) return;
    sl.initialized = true;
    sl.enabled = false;
    sl.orig_w = output_w;

    const size_t row_sz = ggml_row_size(output_w->type, output_w->ne[0]);
    if (output_w->nb[1] != row_sz) return;
    FILE * fp = std::fopen(env_path, "rb");
    if (!fp) return;
    uint32_t cnt = 0;
    if (std::fread(&cnt, sizeof(uint32_t), 1, fp) == 1 && cnt > 0 && (int64_t)cnt <= output_w->ne[1]) {
        sl.ids.resize(cnt);
        if (std::fread(sl.ids.data(), sizeof(int32_t), cnt, fp) == cnt) {
            bool ids_valid = true;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (sl.ids[i] < 0 || (int64_t)sl.ids[i] >= output_w->ne[1] || (i > 0 && sl.ids[i] <= sl.ids[i - 1])) {
                    ids_valid = false;
                    break;
                }
            }
            if (!ids_valid) {
                std::fclose(fp);
                return;
            }
            sl.n_vocab = output_w->ne[1];
            sl.n_short = (int64_t)cnt;
            const size_t bytes = (size_t)cnt * row_sz;
            const size_t alloc_sz = ((bytes + 4095) / 4096) * 4096;
            if (sl.cpu_buf) { ggml_backend_buffer_free(sl.cpu_buf); sl.cpu_buf = nullptr; }
            if (sl.raw_buf) {
#ifdef _WIN32
                _aligned_free(sl.raw_buf);
#else
                std::free(sl.raw_buf);
#endif
                sl.raw_buf = nullptr;
            }
#ifdef _WIN32
            sl.raw_buf = (uint8_t *)_aligned_malloc(alloc_sz, 4096);
#else
            sl.raw_buf = (uint8_t *)std::aligned_alloc(4096, alloc_sz);
#endif
            if (!sl.raw_buf) {
                std::fclose(fp);
                return;
            }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            if (alloc_sz >= (2u << 20)) madvise(sl.raw_buf, alloc_sz, MADV_HUGEPAGE);
#endif
            const uint8_t * sb = (const uint8_t *)output_w->data;
            for (uint32_t i = 0; i < cnt; ++i) {
                std::memcpy(sl.raw_buf + (size_t)i * row_sz, sb + (size_t)sl.ids[i] * row_sz, row_sz);
            }
            sl.short_w = *output_w;
            std::snprintf(sl.short_w.name, sizeof(sl.short_w.name), is_draft ? "short_draft_out.weight" : "short_tgt_out.weight");
            sl.short_w.ne[1] = sl.n_short;
            sl.short_w.nb[2] = bytes;
            sl.short_w.nb[3] = bytes;
            sl.short_w.data  = sl.raw_buf;
            sl.short_w.view_src = nullptr;
            sl.short_w.view_offs = 0;
            sl.cpu_buf = ggml_backend_cpu_buffer_from_ptr(sl.raw_buf, alloc_sz);
            sl.short_w.buffer = sl.cpu_buf;
            const char * t0 = ggml_type_name(sl.short_w.type);
            iqk_repack_tensor(&sl.short_w);
            const char * t1 = ggml_type_name(sl.short_w.type);
            sl.enabled = true;
            fprintf(stderr, "[qwen4-sl-%s] ACTIVE (zero-pad AVX): %lld -> %lld rows (%.1f -> %.1f MiB, %.2fx, %s -> %s)\n",
                    is_draft ? "draft" : "tgt",
                    (long long)sl.n_vocab, (long long)sl.n_short,
                    (double)(sl.n_vocab * row_sz) / 1048576.0,
                    (double)(sl.n_short * row_sz) / 1048576.0,
                    (double)sl.n_vocab / (double)sl.n_short, t0, t1);
        }
    }
    std::fclose(fp);
}

static void qwen4_sl_scatter1_cb(ggml_tensor * dst, const ggml_tensor * b, int ith, int nth, void * userdata) {
    const auto * sl = static_cast<const qwen4_sl_slot *>(userdata);
    const int64_t n_vocab = sl->n_vocab;
    const int64_t n_cols  = b->ne[1];
    const int64_t c0 = (n_vocab * ith) / nth;
    const int64_t c1 = (n_vocab * (ith + 1)) / nth;
    auto it_beg = std::lower_bound(sl->ids.begin(), sl->ids.end(), (int32_t)c0);
    auto it_end = std::lower_bound(sl->ids.begin(), sl->ids.end(), (int32_t)c1);
    for (int64_t col = 0; col < n_cols; ++col) {
        float * d = (float *)((char *)dst->data + (size_t)col * dst->nb[1]);
        const float * s = (const float *)((const char *)b->data + (size_t)col * b->nb[1]);
        int64_t i = c0;
#if defined(__AVX512F__)
        const __m512 vneg16 = _mm512_set1_ps(-1e9f);
        for (; i + 15 < c1; i += 16) _mm512_storeu_ps(d + i, vneg16);
#endif
#if defined(__AVX2__)
        const __m256 vneg8 = _mm256_set1_ps(-1e9f);
        for (; i + 7 < c1; i += 8) _mm256_storeu_ps(d + i, vneg8);
#endif
        for (; i < c1; ++i) d[i] = -1e9f;
        for (auto it = it_beg; it != it_end; ++it) d[*it] = s[it - sl->ids.begin()];
    }
}

inline ggml_tensor * qwen4_shortlist_mm(ggml_context * ctx0, ggml_tensor * output_w, ggml_tensor * cur, bool is_draft) {
    const char * env_path = is_draft ? std::getenv("QWEN4_DRAFT_SHORTLIST_FILE") : std::getenv("QWEN4_SHORTLIST_FILE");
    if (!env_path || env_path[0] == '\0' || !output_w || !output_w->data) return nullptr;
    auto & sl = qwen4_sl_get_slot(is_draft);
    if (!sl.initialized || sl.orig_w != output_w) {
        qwen4_sl_init_slot(output_w, is_draft);
    }
    if (!sl.enabled) return nullptr;
    ggml_tensor * logits_s = ggml_mul_mat(ctx0, &sl.short_w, cur);
    // Zero-pad single-op allocation: resize map_custom1 output directly to [n_vocab, nt]
    ggml_tensor * out = ggml_map_custom1(ctx0, logits_s, qwen4_sl_scatter1_cb, GGML_N_TASKS_MAX, &sl);
    out->ne[0] = sl.n_vocab;
    out->nb[1] = (size_t)sl.n_vocab * sizeof(float);
    out->nb[2] = out->nb[1] * (size_t)out->ne[1];
    out->nb[3] = out->nb[2] * (size_t)out->ne[2];
    return out;
}
''')

# 4B. src/llama.cpp: pre-init shortlists BEFORE iqk_repack_tensor so Target still repacks cleanly
l_cpp = IK_DIR / "src/llama.cpp"
lsrc = _read(l_cpp)
if "qwen4_sl_init_slot" not in lsrc:
    lsrc = '#include "graphs/qwen4_shortlist.h"\n' + lsrc
    needle = "                    iqk_repack_tensor(it.second);"
    assert needle in lsrc, "Missing iqk_repack_tensor anchor in llama.cpp"
    repl = (
        '                    if (it.first == "output.weight") {\n'
        '                        qwen4_sl_init_slot(it.second, false);\n'
        '                        qwen4_sl_init_slot(it.second, true);\n'
        '                    }\n'
        '                    iqk_repack_tensor(it.second);'
    )
    _write(l_cpp, lsrc.replace(needle, repl, 1))
    print("[4/9] Patched src/llama.cpp + wrote src/graphs/qwen4_shortlist.h")

# 5. src/graphs/build_qwen4exp.cpp: wire shortlists (QWEN4_MTP_K is now applied via Token-alpha in Patch 2A)
q4_cpp = IK_DIR / "src/graphs/build_qwen4exp.cpp"
q4src = _read(q4_cpp)
if "qwen4_shortlist.h" not in q4src:
    q4src = '#include "qwen4_shortlist.h"\n' + q4src
    old_call = "cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);"
    old_mtp_call = "cur = llm_build_lora_mm(lctx, ctx0, mtp_output, cur);"
    tgt_call = (
        "if (ggml_tensor * sl_out = qwen4_shortlist_mm(ctx0, model.output, cur, false)) {\n"
        "        cur = sl_out;\n"
        "    } else {\n"
        "        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);\n"
        "    }"
    )
    if old_mtp_call in q4src:
        assert q4src.count(old_mtp_call) == 1, f"Expected 1 mtp_output site, got {q4src.count(old_mtp_call)}"
        assert q4src.count(old_call) == 1, f"Expected 1 model.output site, got {q4src.count(old_call)}"
        draft_call_mtp = (
            "if (ggml_tensor * sl_out = qwen4_shortlist_mm(ctx0, mtp_output, cur, true)) {\n"
            "            cur = sl_out;\n"
            "        } else {\n"
            "            cur = llm_build_lora_mm(lctx, ctx0, mtp_output, cur);\n"
            "        }"
        )
        q4src = q4src.replace(old_mtp_call, draft_call_mtp, 1).replace(old_call, tgt_call, 1)
    else:
        parts = q4src.split(old_call)
        assert len(parts) == 3, f"Expected 2 model.output sites, got {len(parts) - 1}"
        draft_call = (
            "if (ggml_tensor * sl_out = qwen4_shortlist_mm(ctx0, model.output, cur, true)) {\n"
            "            cur = sl_out;\n"
            "        } else {\n"
            "            cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);\n"
            "        }"
        )
        q4src = parts[0] + draft_call + parts[1] + tgt_call + parts[2]
    _write(q4_cpp, q4src)
    print("[5/9] Patched src/graphs/build_qwen4exp.cpp (16k MTP draft + QWEN4_MTP_K)")


# 6. ggml/src/ggml.c: Cache-line-padded sync state + zero-barrier 1-token stack quant +
#    noop-skipping sibling MUL_MAT lookahead + 1-token MoE fast path (~480 barriers removed/tok)
gsrc = _read(ggml_c)
if "local_q_mm" not in gsrc:
    old_shared = """struct ggml_compute_state_shared {
    const struct ggml_cgraph * cgraph;
    const struct ggml_cplan * cplan;

    int n_threads;
    int n_batch;

    // synchronization primitives
    atomic_int n_barrier;
    atomic_int n_barrier_passed;

    ggml_abort_callback abort_callback; // abort ggml_graph_compute when true
    void * abort_callback_data;

    atomic_int current_chunk; // currently processing chunk during mul_mat, shared between all the threads

    enum ggml_status ec;
};"""
    assert old_shared in gsrc, "Missing ggml_compute_state_shared anchor in ggml.c"
    new_shared = """// QWEN4_ZERO_BARRIER_FASTPATH
struct ggml_compute_state_shared {
    const struct ggml_cgraph * cgraph;
    const struct ggml_cplan * cplan;

    int n_threads;
    int n_batch;

    ggml_abort_callback abort_callback; // abort ggml_graph_compute when true
    void * abort_callback_data;

    enum ggml_status ec;

    // Separate 64-byte cache lines to eliminate false sharing across cores
    char _pad0[64];
    atomic_int n_barrier;
    char _pad1[64];
    atomic_int n_barrier_passed;
    char _pad2[64];
    atomic_int current_chunk;
    char _pad3[64];
};"""
    gsrc = gsrc.replace(old_shared, new_shared, 1)

    old_init = """    struct ggml_compute_state_shared state_shared = {
        /*.cgraph                  =*/ cgraph,
        /*.cgraph_plan             =*/ cplan,
        /*.n_threads               =*/ n_threads,
        /*.n_batch                 =*/ cgraph->n_batch,
        /*.n_barrier               =*/ 0,
        /*.n_barrier_passed        =*/ 0,
        /*.abort_callback          =*/ NULL,
        /*.abort_callback_data     =*/ NULL,
        /*.current_chunk           =*/ 0,
        /*.ec                      =*/ GGML_STATUS_SUCCESS,
    };"""
    assert old_init in gsrc, "Missing state_shared initializer anchor in ggml.c"
    new_init = """    struct ggml_compute_state_shared state_shared = {
        .cgraph              = cgraph,
        .cplan               = cplan,
        .n_threads           = n_threads,
        .n_batch             = cgraph->n_batch,
        .abort_callback      = NULL,
        .abort_callback_data = NULL,
        .ec                  = GGML_STATUS_SUCCESS,
        .n_barrier           = 0,
        .n_barrier_passed    = 0,
        .current_chunk       = 0,
    };"""
    gsrc = gsrc.replace(old_init, new_init, 1)

    has_aec = "struct iqk_exact_cols" in gsrc
    ec_arg = ", NULL" if has_aec else ""
    aec_guard = " && !(cgraph && node_n < cgraph->n_nodes - 1 && cgraph->nodes[node_n+1]->op == GGML_OP_ADD_EXACT_COLS)" if has_aec else ""
    aec_next_guard = " || (next_n < cgraph->n_nodes - 1 && cgraph->nodes[next_n+1]->op == GGML_OP_ADD_EXACT_COLS)" if has_aec else ""

    old_mm_start = """    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;"""
    assert old_mm_start in gsrc, "Missing mul_mat src1 quant anchor in ggml.c"
    new_mm_start = f"""#if GGML_USE_IQK_MULMAT
    // Zero-barrier L1-private stack quantization for 1-token decode & MTP draft (ne11 == 1)
    if (src1->type == GGML_TYPE_F32 && src1->type != vec_dot_type &&
            dst->type == GGML_TYPE_F32 && ne11 == 1 && ne12 == 1 && ne13 == 1{aec_guard}) {{
        const size_t row_size_s = ggml_row_size(vec_dot_type, ne10);
        if (row_size_s <= 10240) {{
#if defined(_MSC_VER)
            __declspec(align(64)) char local_q[10240];
#else
            _Alignas(64) char local_q[10240];
#endif
            iqk_quantize_any(src1->type, vec_dot_type, ne10, 1, 1, 1, nb10, nb11, nb12, nb13,
                    src1->data, local_q, local_q, type_traits[src1->type].to_float, from_float, 0, 1);
            if (iqk_mul_mat_4d(ne01, 1, ne00,
                        ne02, ne03, 1, 1, nb02, nb03, row_size_s, row_size_s,
                        nb2/sizeof(float), nb3/sizeof(float),
                        src0->type, src0->data, nb01,
                        vec_dot_type, local_q, row_size_s,
                        (float *)dst->data, nb1/sizeof(float), ith, nth{ec_arg})) {{
                if (!cgraph || type == GGML_TYPE_F8_E4M3_KS) return node_n;
                while (node_n < cgraph->n_nodes - 1) {{
                    int next_n = node_n + 1;
                    while (next_n < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[next_n])) {{
                        ++next_n;
                    }}
                    if (next_n >= cgraph->n_nodes) break;
                    struct ggml_tensor * dst_next = cgraph->nodes[next_n];
                    if (dst_next->op != GGML_OP_MUL_MAT ||
                        dst_next->src[1] != src1 ||
                        dst_next->src[0] == dst ||
                        dst_next->src[0]->view_src == dst ||
                        dst_next->src[0]->type == GGML_TYPE_F8_E4M3_KS ||
                        ggml_mul_mat_vec_dot_type(dst_next->src[0], 1, GGML_OP_MUL_MAT) != vec_dot_type{aec_next_guard}) {{
                        break;
                    }}
                    struct ggml_tensor * src0_next = dst_next->src[0];
                    GGML_ASSERT(dst_next->type == GGML_TYPE_F32);
                    GGML_ASSERT(src0_next->ne[0] == ne00);
                    if (!iqk_mul_mat_4d(src0_next->ne[1], 1, ne00,
                        src0_next->ne[2], src0_next->ne[3], 1, 1, src0_next->nb[2], src0_next->nb[3], row_size_s, row_size_s,
                        dst_next->nb[2]/sizeof(float), dst_next->nb[3]/sizeof(float),
                        src0_next->type, src0_next->data, src0_next->nb[1],
                        vec_dot_type, local_q, row_size_s,
                        (float *)dst_next->data, dst_next->nb[1]/sizeof(float), ith, nth{ec_arg})) break;
                    node_n = next_n;
                }}
                return node_n;
            }}
        }}
    }}
#endif

    if (src1->type != vec_dot_type) {{
        char * wdata = params->wdata;"""
    gsrc = gsrc.replace(old_mm_start, new_mm_start, 1)

    old_mm_loop_aec = """            while (node_n < cgraph->n_nodes - 1 &&
                   cgraph->nodes[node_n+1]->op == GGML_OP_MUL_MAT &&
                   cgraph->nodes[node_n+1]->src[1] == src1 &&
                   cgraph->nodes[node_n+1]->src[0]->type != GGML_TYPE_F8_E4M3_KS &&
                   type_traits[cgraph->nodes[node_n+1]->src[0]->type].vec_dot_type == vec_dot_type) {
                struct ggml_tensor * dst_next  = cgraph->nodes[node_n+1];
                struct ggml_tensor * src0_next = dst_next->src[0];
                GGML_ASSERT(dst_next->type == GGML_TYPE_F32);
                GGML_ASSERT(src0_next->ne[0] == ne00);
                //if (ith == 0) printf("Fusing %s\\n", src0_next->name);
                struct iqk_exact_cols ec_next;
                const bool fold_next = ggml_nt_aec_fold(cgraph, node_n + 1, dst_next, src1, &ec_next);
                const bool done_next = iqk_mul_mat_4d(src0_next->ne[1], ne11, ne00,
                    src0_next->ne[2], src0_next->ne[3], ne12, ne13, src0_next->nb[2], src0_next->nb[3], row_size*ne11, row_size*ne11*ne12,
                    dst_next->nb[2]/sizeof(float), dst_next->nb[3]/sizeof(float),
                    src0_next->type, src0_next->data, src0_next->nb[1],
                    vec_dot_type, wdata, row_size,
                    (float *)dst_next->data, dst_next->nb[1]/sizeof(float), ith, nth, fold_next ? &ec_next : NULL);
                if (!done_next) break;
                ++node_n;
                if (fold_next) ++node_n;
                if (n_aec < (int)(sizeof(aec)/sizeof(aec[0])) && node_n < cgraph->n_nodes - 1 &&
                    cgraph->nodes[node_n+1]->op == GGML_OP_ADD_EXACT_COLS &&
                    cgraph->nodes[node_n+1]->src[0] == dst_next && cgraph->nodes[node_n+1]->src[1] == src1) {
                    aec[n_aec++] = cgraph->nodes[++node_n];
                }
            }"""
    new_mm_loop_aec = """            while (node_n < cgraph->n_nodes - 1) {
                int next_n = node_n + 1;
                while (next_n < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[next_n])) {
                    ++next_n;
                }
                if (next_n >= cgraph->n_nodes) break;
                struct ggml_tensor * dst_next  = cgraph->nodes[next_n];
                if (dst_next->op != GGML_OP_MUL_MAT ||
                    dst_next->src[1] != src1 ||
                    dst_next->src[0] == dst ||
                    dst_next->src[0]->view_src == dst ||
                    dst_next->src[0]->type == GGML_TYPE_F8_E4M3_KS ||
                    ggml_mul_mat_vec_dot_type(dst_next->src[0], ne11, GGML_OP_MUL_MAT) != vec_dot_type) {
                    break;
                }
                struct ggml_tensor * src0_next = dst_next->src[0];
                GGML_ASSERT(dst_next->type == GGML_TYPE_F32);
                GGML_ASSERT(src0_next->ne[0] == ne00);
                struct iqk_exact_cols ec_next;
                const bool fold_next = ggml_nt_aec_fold(cgraph, next_n, dst_next, src1, &ec_next);
                const bool done_next = iqk_mul_mat_4d(src0_next->ne[1], ne11, ne00,
                    src0_next->ne[2], src0_next->ne[3], ne12, ne13, src0_next->nb[2], src0_next->nb[3], row_size*ne11, row_size*ne11*ne12,
                    dst_next->nb[2]/sizeof(float), dst_next->nb[3]/sizeof(float),
                    src0_next->type, src0_next->data, src0_next->nb[1],
                    vec_dot_type, wdata, row_size,
                    (float *)dst_next->data, dst_next->nb[1]/sizeof(float), ith, nth, fold_next ? &ec_next : NULL);
                if (!done_next) break;
                node_n = next_n;
                if (fold_next) ++node_n;
                if (n_aec < (int)(sizeof(aec)/sizeof(aec[0])) && node_n < cgraph->n_nodes - 1 &&
                    cgraph->nodes[node_n+1]->op == GGML_OP_ADD_EXACT_COLS &&
                    cgraph->nodes[node_n+1]->src[0] == dst_next && cgraph->nodes[node_n+1]->src[1] == src1) {
                    aec[n_aec++] = cgraph->nodes[++node_n];
                }
            }"""

    old_mm_loop = """            while (node_n < cgraph->n_nodes - 1 &&
                   cgraph->nodes[node_n+1]->op == GGML_OP_MUL_MAT &&
                   cgraph->nodes[node_n+1]->src[1] == src1 &&
                   cgraph->nodes[node_n+1]->src[0]->type != GGML_TYPE_F8_E4M3_KS &&
                   type_traits[cgraph->nodes[node_n+1]->src[0]->type].vec_dot_type == vec_dot_type) {
                struct ggml_tensor * dst_next  = cgraph->nodes[node_n+1];
                struct ggml_tensor * src0_next = dst_next->src[0];
                GGML_ASSERT(dst_next->type == GGML_TYPE_F32);
                GGML_ASSERT(src0_next->ne[0] == ne00);
                //if (ith == 0) printf("Fusing %s\\n", src0_next->name);
                if (!iqk_mul_mat_4d(src0_next->ne[1], ne11, ne00,
                    src0_next->ne[2], src0_next->ne[3], ne12, ne13, src0_next->nb[2], src0_next->nb[3], row_size*ne11, row_size*ne11*ne12,
                    dst_next->nb[2]/sizeof(float), dst_next->nb[3]/sizeof(float),
                    src0_next->type, src0_next->data, src0_next->nb[1],
                    vec_dot_type, wdata, row_size,
                    (float *)dst_next->data, dst_next->nb[1]/sizeof(float), ith, nth)) break;
                ++node_n;
            }"""
    new_mm_loop = """            while (node_n < cgraph->n_nodes - 1) {
                int next_n = node_n + 1;
                while (next_n < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[next_n])) {
                    ++next_n;
                }
                if (next_n >= cgraph->n_nodes) break;
                struct ggml_tensor * dst_next  = cgraph->nodes[next_n];
                if (dst_next->op != GGML_OP_MUL_MAT ||
                    dst_next->src[1] != src1 ||
                    dst_next->src[0] == dst ||
                    dst_next->src[0]->view_src == dst ||
                    dst_next->src[0]->type == GGML_TYPE_F8_E4M3_KS ||
                    ggml_mul_mat_vec_dot_type(dst_next->src[0], ne11, GGML_OP_MUL_MAT) != vec_dot_type) {
                    break;
                }
                struct ggml_tensor * src0_next = dst_next->src[0];
                GGML_ASSERT(dst_next->type == GGML_TYPE_F32);
                GGML_ASSERT(src0_next->ne[0] == ne00);
                if (!iqk_mul_mat_4d(src0_next->ne[1], ne11, ne00,
                    src0_next->ne[2], src0_next->ne[3], ne12, ne13, src0_next->nb[2], src0_next->nb[3], row_size*ne11, row_size*ne11*ne12,
                    dst_next->nb[2]/sizeof(float), dst_next->nb[3]/sizeof(float),
                    src0_next->type, src0_next->data, src0_next->nb[1],
                    vec_dot_type, wdata, row_size,
                    (float *)dst_next->data, dst_next->nb[1]/sizeof(float), ith, nth)) break;
                node_n = next_n;
            }"""
    if has_aec:
        assert old_mm_loop_aec in gsrc, "Missing exact-cols sibling mul_mat lookahead anchor in ggml.c"
        gsrc = gsrc.replace(old_mm_loop_aec, new_mm_loop_aec, 1)
    else:
        assert old_mm_loop in gsrc, "Missing fallback sibling mul_mat lookahead anchor in ggml.c"
        gsrc = gsrc.replace(old_mm_loop, new_mm_loop, 1)

    old_mmid_hook = """    if (ggml_compute_forward_moe_clear_empty(ids, dst, n_as, ith, nth, true)) {
        return;
    }"""
    assert old_mmid_hook in gsrc, "Missing mul_mat_id clear_empty anchor in ggml.c"
    new_mmid_hook = """    if (ggml_compute_forward_moe_clear_empty(ids, dst, n_as, ith, nth, true)) {
        return;
    }

#if GGML_USE_IQK_MULMAT && defined(GGML_EXPERT_CHUNKING)
    // Zero-barrier single-token MoE down-proj fast path (eliminates 40 internal barriers/tok)
    if (ne13 == 1 && ne12 == 1 && dst->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
            src1->type != vec_dot_type && n_ids <= 16) {
        const size_t row_size_mm = ggml_row_size(vec_dot_type, ne10);
        const size_t total_q_mm  = row_size_mm * (size_t) ne11;
        if (total_q_mm <= 16384) {
#if defined(_MSC_VER)
            __declspec(align(64)) char local_q_mm[16384];
#else
            _Alignas(64) char local_q_mm[16384];
#endif
            struct { int32_t i1; int32_t i2; } local_map[16];
            int32_t active_exps[16];
            int n_active = 0;
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *)((const char *)ids->data + id*ids->nb[0]);
                if (i02 < 0 || i02 >= n_as) {
                    if (id % nth == ith) {
                        memset((char *)dst->data + id*dst->nb[1], 0, dst->ne[0]*sizeof(float));
                    }
                    continue;
                }
                const int i1_idx = id % ne11;
                from_float((const float *)((const char *)src1->data + (size_t)i1_idx*nb11),
                           (void *)(local_q_mm + (size_t)i1_idx*row_size_mm), ne10);
                active_exps[n_active] = i02;
                local_map[n_active].i1 = id;
                local_map[n_active].i2 = 0;
                ++n_active;
            }
            const int chunks_per_expert = MAX(1, MIN(nth, (int)(ne01 / 32)));
            const int total_chunks = n_active * chunks_per_expert;
            if (n_active == 0) return;
            if (total_chunks >= nth) {
                bool ok = true;
                for (int cid = ith; cid < total_chunks; cid += nth) {
                    const int e_idx = cid / chunks_per_expert;
                    const int l_chk = cid % chunks_per_expert;
                    const int cur_a = active_exps[e_idx];
                    const char * src0_cur = (const char *)src0->data + (size_t)cur_a*nb02;
                    if (!iqk_mul_mat_moe(ne01, 1, ne00, ne11,
                            src0->type, src0_cur, nb01,
                            vec_dot_type, local_q_mm, row_size_mm,
                            (float *)dst->data, nb1, nb2,
                            &local_map[e_idx], l_chk, chunks_per_expert)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return;
            }
        }
    }
#endif"""
    gsrc = gsrc.replace(old_mmid_hook, new_mmid_hook, 1)

    old_ug_hook = """    if (ggml_compute_forward_moe_clear_empty(ids, dst, n_as, ith, nth,
            dst->op_params[GGML_MOE_UP_GATE_NO_WRITE_EMPTY] == 0)) {
        return;
    }"""
    assert old_ug_hook in gsrc, "Missing moe_fused_up_gate clear_empty anchor in ggml.c"
    ec_ug_arg = ", NULL, NULL" if has_aec else ""
    new_ug_hook = f"""    if (ggml_compute_forward_moe_clear_empty(ids, dst, n_as, ith, nth,
            dst->op_params[GGML_MOE_UP_GATE_NO_WRITE_EMPTY] == 0)) {{
        return;
    }}

#if GGML_USE_IQK_MULMAT && defined(GGML_EXPERT_CHUNKING)
    // Zero-barrier single-token MoE up+gate fast path (eliminates 40 internal barriers/tok)
    if (ne13 == 1 && ne12 == 1 && ne11 == 1 && dst->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
            src1->type != vec_dot_type && type != GGML_TYPE_F8_E4M3_KS && n_ids <= 16) {{
        const size_t row_size_ug_s = ggml_row_size(vec_dot_type, ne10);
        if (row_size_ug_s <= 16384) {{
#if defined(_MSC_VER)
            __declspec(align(64)) char local_q_ug[16384];
#else
            _Alignas(64) char local_q_ug[16384];
#endif
            ggml_from_float_t const from_float_ug = type_traits[vec_dot_type].from_float;
            from_float_ug((const float *)src1->data, (void *)local_q_ug, ne10);
            struct {{ int32_t i1; int32_t i2; }} local_map[16];
            int32_t active_exps[16];
            int n_active = 0;
            for (int id = 0; id < n_ids; ++id) {{
                const int32_t i02 = *(const int32_t *)((const char *)ids->data + id*ids->nb[0]);
                if (i02 < 0 || i02 >= n_as) {{
                    if (id % nth == ith) {{
                        memset((char *)dst->data + id*dst->nb[1], 0, dst->ne[0]*sizeof(float));
                    }}
                    continue;
                }}
                active_exps[n_active] = i02;
                local_map[n_active].i1 = id;
                local_map[n_active].i2 = 0;
                ++n_active;
            }}
            const float limit_s = *(const float *)(dst->op_params + 1);
            const float situ_beta_s = *(const float *)(dst->op_params + 2);
            const float situ_beta_linear_s = *(const float *)(dst->op_params + 3);
            const int64_t nr0_base_s = src0_2 ? ne01 : ne01/2;
            const int chunks_per_expert_s = MAX(1, MIN(nth, (int)(nr0_base_s / 32)));
            const int total_chunks_s = n_active * chunks_per_expert_s;
            for (int cid = ith; cid < total_chunks_s; cid += nth) {{
                const int e_idx = cid / chunks_per_expert_s;
                const int l_chk = cid % chunks_per_expert_s;
                const int cur_a = active_exps[e_idx];
                const char *s1_cur, *s2_cur, *ub_cur = NULL, *gb_cur = NULL;
                if (src0_2) {{
                    s1_cur = (const char *)src0_1->data + (size_t)cur_a*nb02;
                    s2_cur = (const char *)src0_2->data + (size_t)cur_a*nb02;
                    ub_cur = up_b   ? (const char *)up_b->data   + (size_t)cur_a*nb41 : NULL;
                    gb_cur = gate_b ? (const char *)gate_b->data + (size_t)cur_a*nb51 : NULL;
                }} else {{
                    s2_cur = (const char *)src0_1->data + (size_t)cur_a*nb02;
                    s1_cur = s2_cur + nb02/2;
                    if (up_b) {{
                        gb_cur = (const char *)up_b->data + (size_t)cur_a*nb41;
                        ub_cur = gb_cur + nb41/2;
                    }}
                }}
                if (!iqk_moe_fused_up_gate(nr0_base_s, 1, ne00, 1, dst->op_params[0],
                        type, s1_cur, s2_cur, nb01,
                        vec_dot_type, local_q_ug, row_size_ug_s,
                        ub_cur, gb_cur,
                        (float *)dst->data, nb1, nb2,
                        &local_map[e_idx], limit_s, situ_beta_s, situ_beta_linear_s, l_chk, chunks_per_expert_s{ec_ug_arg})) {{
                    GGML_ABORT("fatal error");
                }}
            }}
            return;
        }}
    }}
#endif"""
    gsrc = gsrc.replace(old_ug_hook, new_ug_hook, 1)
    _write(ggml_c, gsrc)
    print("[6/9] Patched ggml/src/ggml.c (zero-barrier 1-tok MUL_MAT + MoE fast path + padded sync)")
elif "if (total_chunks >= nth)" not in gsrc:
    raise RuntimeError("Outdated ggml.c patch detected; run 'git checkout -- .' in ik_llama.cpp and re-run patch_ik_llama.py")

# 7. src/llama.cpp: Repack 220 file-aliased create_pair tensors under -dple (Q4_0_R8 / Q5_0_R4 / Q8_0_R8)
#    + release unused output.weight pages via MADV_DONTNEED when target shortlist is active
lsrc = _read(l_cpp)
if "n_pair_repacked" not in lsrc:
    old_rtr = """        if (!ml.use_mmap || keep_ple_mapping) {
            // row views of a file weight keep the file type
            std::unordered_set<const ggml_tensor *> viewed_weights;
            for (auto& it : model.tensors_by_name) {
                if (it.second->view_src && ml.get_weight(ggml_get_name(it.second->view_src))) {
                    viewed_weights.insert(it.second->view_src);
                }
            }
            for (auto& it : model.tensors_by_name) {
                if (ggml_backend_buffer_is_host(it.second->buffer)) {
                    auto orig_type = it.second->type;
                    if (it.second->view_src || viewed_weights.count(it.second)) continue;
                    if (tensor_is_file_aliased(it.second)) {
                        if ((ggml_type) iqk_repacked_type(it.second) != it.second->type) {
                            ++n_skipped;
                        }
                        continue;
                    }
                    if (it.first == "output.weight") {
                        qwen4_sl_init_slot(it.second, false);
                        qwen4_sl_init_slot(it.second, true);
                    }
                    iqk_repack_tensor(it.second);
                    if (it.second->type != orig_type) ++n_repacked;
                }
            }
        }"""
    new_rtr = """        if (!ml.use_mmap || keep_ple_mapping) {
            // QWEN4_DPLE_PAIR_REPACK: Direct layer repacking of 220 paired Qwen4 tensors under -dple
            // (supports Q4_0 -> Q4_0_R8, Q5_0 -> Q5_0_R4, Q8_0 -> Q8_0_R8) + pointer-safe rollback
            // + MADV_DONTNEED on unused full output.weight when target shortlist is active.
            int n_pair_repacked = 0;
            int n_hc_repacked = 0;
            std::unordered_set<const ggml_tensor *> handled_parents;

            if (model.arch == LLM_ARCH_QWEN4EXP) {
                struct qwen4_owned_buf {
                    uint8_t * raw = nullptr;
                    ggml_backend_buffer_t buf = nullptr;
                    ~qwen4_owned_buf() {
                        if (buf) ggml_backend_buffer_free(buf);
                        if (raw) {
#ifdef _WIN32
                            _aligned_free(raw);
#else
                            std::free(raw);
#endif
                        }
                    }
                };
                static std::vector<std::unique_ptr<qwen4_owned_buf>> g_qwen4_repack_pool;
                static std::mutex g_qwen4_repack_mtx;

                auto alloc_thp_buf = [&](size_t bytes) -> std::unique_ptr<qwen4_owned_buf> {
                    if (bytes == 0) return nullptr;
                    const size_t alloc_sz = ((bytes + 4095u) / 4096u) * 4096u;
                    auto h = std::make_unique<qwen4_owned_buf>();
#ifdef _WIN32
                    h->raw = (uint8_t *)_aligned_malloc(alloc_sz, 4096u);
#else
                    h->raw = (uint8_t *)std::aligned_alloc(4096u, alloc_sz);
#endif
                    if (!h->raw) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                    if (alloc_sz >= (2u << 20)) madvise(h->raw, alloc_sz, MADV_HUGEPAGE);
#endif
                    h->buf = ggml_backend_cpu_buffer_from_ptr(h->raw, alloc_sz);
                    return h;
                };

                auto release_mmap_interior = [&](const void * ptr, size_t bytes) {
#if (defined(__linux__) || defined(__APPLE__)) && defined(MADV_DONTNEED)
                    const uintptr_t ps = (uintptr_t)sysconf(_SC_PAGESIZE);
                    const uintptr_t mask = ps > 0 ? (ps - 1u) : 4095u;
                    uintptr_t p0 = ((uintptr_t)ptr + mask) & ~mask;
                    uintptr_t p1 = ((uintptr_t)ptr + bytes) & ~mask;
                    if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_DONTNEED);
#else
                    (void)ptr; (void)bytes;
#endif
                };

                auto repack_aligned_pair = [&](ggml_tensor * a, ggml_tensor * b) {
                    if (!a || !b) return;
                    ggml_tensor * parent = a->view_src;
                    if (!parent || b->view_src != parent) return;
                    if (!parent->buffer || !ggml_backend_buffer_is_host(parent->buffer)) return;
                    if (handled_parents.count(parent)) return;
                    auto new_t = (ggml_type) iqk_repacked_type(parent);
                    if (new_t == parent->type) return;
                    const int gran = (new_t == GGML_TYPE_Q4_0_R8 || new_t == GGML_TYPE_Q8_0_R8 ||
                                      new_t == GGML_TYPE_Q2_0_R8 || new_t == GGML_TYPE_Q8_K_R8 ||
                                      new_t == GGML_TYPE_IQ4_XS_R8 || new_t == GGML_TYPE_MXFP4_R8) ? 8 : 4;
                    if (parent->ne[1] % gran != 0 || a->ne[1] % gran != 0 || b->ne[1] % gran != 0) return;
                    if (a->nb[1] != parent->nb[1] || b->nb[1] != parent->nb[1]) return;
                    if (a->view_offs % (gran * parent->nb[1]) != 0 || b->view_offs % (gran * parent->nb[1]) != 0) return;

                    const bool was_aliased = tensor_is_file_aliased(parent);
                    void * const orig_data = parent->data;
                    ggml_backend_buffer_t const orig_buf = parent->buffer;
                    const size_t nbytes = ggml_nbytes(parent);
                    std::unique_ptr<qwen4_owned_buf> holder;
                    if (was_aliased) {
                        holder = alloc_thp_buf(nbytes);
                        if (!holder) return;
                        std::memcpy(holder->raw, orig_data, nbytes);
                        parent->data   = holder->raw;
                        parent->buffer = holder->buf;
                    }

                    auto orig_type = parent->type;
                    iqk_repack_tensor(parent);
                    if (parent->type != orig_type) {
                        a->data = (char *)parent->data + a->view_offs;
                        b->data = (char *)parent->data + b->view_offs;
                        a->type = parent->type;
                        b->type = parent->type;
                        if (holder) {
                            release_mmap_interior(orig_data, nbytes);
                            std::lock_guard<std::mutex> lk(g_qwen4_repack_mtx);
                            g_qwen4_repack_pool.push_back(std::move(holder));
                        }
                        handled_parents.insert(parent);
                        ++n_repacked;
                        ++n_pair_repacked;
                    } else if (holder) {
                        parent->data   = orig_data;
                        parent->buffer = orig_buf;
                    }
                };

                auto repack_hc_pair = [&](ggml_tensor * w_down, ggml_tensor * w_inj) {
                    if (!w_down || !w_inj) return;
                    ggml_tensor * parent = w_down->view_src;
                    if (!parent || w_inj->view_src != parent) return;
                    if (!parent->buffer || !ggml_backend_buffer_is_host(parent->buffer)) return;
                    if (w_down->type != w_inj->type) return;
                    const ggml_type orig_hc_t = w_down->type;
                    const auto new_hc_t = (ggml_type) iqk_repacked_type(w_down);
                    if (new_hc_t == orig_hc_t) return;
                    const int gran = (new_hc_t == GGML_TYPE_Q4_0_R8 || new_hc_t == GGML_TYPE_Q8_0_R8 ||
                                      new_hc_t == GGML_TYPE_Q2_0_R8 || new_hc_t == GGML_TYPE_Q8_K_R8 ||
                                      new_hc_t == GGML_TYPE_IQ4_XS_R8 || new_hc_t == GGML_TYPE_MXFP4_R8) ? 8 : 4;
                    if (w_down->ne[1] % gran != 0 || w_inj->ne[1] <= 0 || w_inj->ne[1] > gran) return;
                    if (w_down->view_offs != 0) return;

                    const size_t row_sz = ggml_row_size(orig_hc_t, w_inj->ne[0]);
                    if (w_inj->nb[1] != row_sz || w_down->nb[1] != row_sz) return;
                    const size_t bytes_down = (size_t)w_down->ne[1] * row_sz;
                    const size_t bytes_inj_pad = (size_t)gran * row_sz;

                    auto h_inj = alloc_thp_buf(bytes_inj_pad);
                    if (!h_inj) return;
                    std::memset(h_inj->raw, 0, bytes_inj_pad);
                    std::memcpy(h_inj->raw, (const char *)parent->data + w_inj->view_offs, (size_t)w_inj->ne[1] * row_sz);

                    const bool was_aliased = tensor_is_file_aliased(parent);
                    std::unique_ptr<qwen4_owned_buf> h_down;
                    if (was_aliased) {
                        h_down = alloc_thp_buf(bytes_down);
                        if (!h_down) return;
                        std::memcpy(h_down->raw, parent->data, bytes_down);
                    }

                    // Repack on temporary tensor descriptors first so failure never leaves dangling pointers
                    ggml_tensor tmp_inj = *w_inj;
                    tmp_inj.data      = h_inj->raw;
                    tmp_inj.buffer    = h_inj->buf;
                    tmp_inj.ne[1]     = gran;
                    tmp_inj.nb[2]     = bytes_inj_pad;
                    tmp_inj.nb[3]     = bytes_inj_pad;
                    tmp_inj.view_src  = nullptr;
                    tmp_inj.view_offs = 0;
                    iqk_repack_tensor(&tmp_inj);
                    if (tmp_inj.type != new_hc_t) return;

                    ggml_tensor tmp_down = *w_down;
                    tmp_down.data      = was_aliased ? (void *)h_down->raw : parent->data;
                    tmp_down.buffer    = was_aliased ? h_down->buf : parent->buffer;
                    tmp_down.view_src  = nullptr;
                    tmp_down.view_offs = 0;
                    iqk_repack_tensor(&tmp_down);
                    if (tmp_down.type != new_hc_t) return;

                    if (was_aliased) {
                        release_mmap_interior(parent->data, ggml_nbytes(parent));
                    }
                    *w_inj  = tmp_inj;
                    *w_down = tmp_down;
                    {
                        std::lock_guard<std::mutex> lk(g_qwen4_repack_mtx);
                        g_qwen4_repack_pool.push_back(std::move(h_inj));
                        if (h_down) g_qwen4_repack_pool.push_back(std::move(h_down));
                    }
                    handled_parents.insert(parent);
                    n_hc_repacked += 2;
                    n_repacked += 2;
                };

                for (auto & layer : model.layers) {
                    repack_aligned_pair(layer.wqkv, layer.wqkv_gate);
                    repack_aligned_pair(layer.ssm_beta, layer.ssm_alpha);
                    repack_hc_pair(layer.hc_attn_down, layer.hc_attn_inject);
                    repack_hc_pair(layer.hc_ffn_down,  layer.hc_ffn_inject);
                }
            }

            std::unordered_set<const ggml_tensor *> viewed_weights;
            for (auto& it : model.tensors_by_name) {
                if (it.second->view_src && ml.get_weight(ggml_get_name(it.second->view_src))) {
                    viewed_weights.insert(it.second->view_src);
                }
            }
            for (auto& it : model.tensors_by_name) {
                if (ggml_backend_buffer_is_host(it.second->buffer)) {
                    auto orig_type = it.second->type;
                    if (it.second->view_src || viewed_weights.count(it.second) || handled_parents.count(it.second)) continue;
                    if (tensor_is_file_aliased(it.second)) {
                        if ((ggml_type) iqk_repacked_type(it.second) != it.second->type) {
                            ++n_skipped;
                        }
                        continue;
                    }
                    if (it.first == "output.weight") {
                        qwen4_sl_init_slot(it.second, false);
                        qwen4_sl_init_slot(it.second, true);
                        if (qwen4_sl_get_slot(false).enabled) {
#if (defined(__linux__) || defined(__APPLE__)) && defined(MADV_DONTNEED)
                            const uintptr_t ps = (uintptr_t)sysconf(_SC_PAGESIZE);
                            const uintptr_t mask = ps > 0 ? (ps - 1u) : 4095u;
                            uintptr_t p0 = ((uintptr_t)it.second->data + mask) & ~mask;
                            uintptr_t p1 = ((uintptr_t)it.second->data + ggml_nbytes(it.second)) & ~mask;
                            if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_DONTNEED);
#endif
                            continue;
                        }
                    }
                    iqk_repack_tensor(it.second);
                    if (it.second->type != orig_type) ++n_repacked;
                }
            }
            if (n_pair_repacked > 0 || n_hc_repacked > 0) {
                LLAMA_LOG_INFO("[qwen4-repack] Repacked +%d aligned pair parents & +%d hc down/inject tensors\\n",
                        n_pair_repacked, n_hc_repacked);
            }
        }"""
    assert old_rtr in lsrc, "Missing -rtr repack block anchor in src/llama.cpp"
    lsrc = lsrc.replace(old_rtr, new_rtr, 1)
    _write(l_cpp, lsrc)
    print("[7/9] Patched src/llama.cpp (repack +220 paired tensors Q4/Q5/Q8 + output.weight MADV_DONTNEED)")

# 8. src/graphs/build_qwen4exp.cpp: Fused Hyper-Connections (AVX2/AVX-512 FMA hc_combine + fused scalar hc_scale_silu)
q4src = _read(q4_cpp)
if "qwen4_hc_scale_silu_cb" not in q4src:
    anchor_mix = "// the low-rank down/up pair is a gate over the normalized streams, not a mixing matrix"
    assert anchor_mix in q4src, "Missing qwen4exp_hc_mix comment anchor in build_qwen4exp.cpp"
    fused_kernels = r'''// QWEN4_FUSED_HC: Fused Hyper-Connection kernels (scalar scale+silu; scalar sigmoid + AVX2/AVX-512 FMA combine)
#include <cmath>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

static void qwen4_hc_scale_silu_cb(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    float inv_hc = 0.25f;
    std::memcpy(&inv_hc, &userdata, sizeof(float));
    const int64_t ne0 = a->ne[0];
    const int64_t nrows = ggml_nrows(a);
    const int64_t rpt = (nrows + nth - 1) / nth;
    const int64_t r0 = ith * rpt;
    const int64_t r1 = std::min(nrows, r0 + rpt);
    for (int64_t r = r0; r < r1; ++r) {
        const float * sx = (const float *)((const char *)a->data + (size_t)r * a->nb[1]);
        float * dy = (float *)((char *)dst->data + (size_t)r * dst->nb[1]);
        for (int64_t i = 0; i < ne0; ++i) {
            const float v = sx[i] * inv_hc;
            dy[i] = v / (1.0f + expf(-v));
        }
    }
}

static void qwen4_hc_combine_cb(ggml_tensor * dst, const ggml_tensor * res, const ggml_tensor * blk, const ggml_tensor * inj, int ith, int nth, void * userdata) {
    (void)userdata;
    const int64_t n_embd = dst->ne[0];
    const int64_t hc     = dst->ne[1];
    const int64_t nt     = dst->ne[2];
    const float inv_hc   = 1.0f / (float)hc;

    const int64_t total_rows = hc * nt;
    const int64_t rpt = (total_rows + nth - 1) / nth;
    const int64_t r0 = ith * rpt;
    const int64_t r1 = std::min(total_rows, r0 + rpt);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t t = r / hc;
        const int64_t h = r % hc;
        const float * inj_row = (const float *)((const char *)inj->data + (size_t)t * inj->nb[1]);
        const float w = 2.0f / (1.0f + expf(-inj_row[h] * inv_hc));

        const float * rp = (const float *)((const char *)res->data + (size_t)t * res->nb[2] + (size_t)h * res->nb[1]);
        const float * bp = (const float *)((const char *)blk->data + (size_t)t * blk->nb[1]);
        float * dp       = (float *)((char *)dst->data + (size_t)t * dst->nb[2] + (size_t)h * dst->nb[1]);

        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vw = _mm512_set1_ps(w);
        for (; i + 15 < n_embd; i += 16) {
            _mm512_storeu_ps(dp + i, _mm512_fmadd_ps(_mm512_loadu_ps(bp + i), vw, _mm512_loadu_ps(rp + i)));
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vw8 = _mm256_set1_ps(w);
        for (; i + 7 < n_embd; i += 8) {
            _mm256_storeu_ps(dp + i, _mm256_fmadd_ps(_mm256_loadu_ps(bp + i), vw8, _mm256_loadu_ps(rp + i)));
        }
#endif
        for (; i < n_embd; ++i) {
            dp[i] = rp[i] + w * bp[i];
        }
    }
}

// the low-rank down/up pair is a gate over the normalized streams, not a mixing matrix'''
    q4src = q4src.replace(anchor_mix, fused_kernels, 1)

    old_ss = """    lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);
    cb(lo, "mix_down_scaled", il);
    lo = ggml_silu(ctx0, lo);
    cb(lo, "mix_down_silu", il);"""
    assert old_ss in q4src, "Missing scale+silu anchor in build_qwen4exp.cpp"
    new_ss = """    {
        float inv_hc_f = 1.0f / (float) hc;
        void * ud = nullptr;
        std::memcpy(&ud, &inv_hc_f, sizeof(float));
        lo = ggml_map_custom1(ctx0, lo, qwen4_hc_scale_silu_cb, 1, ud);
    }
    cb(lo, "mix_down_silu", il);"""
    q4src = q4src.replace(old_ss, new_ss, 1)

    old_comb = """    const int32_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    auto inject_scaled = ggml_scale(ctx0, inject, 1.0f / (float) hc);
    cb(inject_scaled, "inject_s", il);
    ggml_tensor * w = ggml_sigmoid(ctx0, inject_scaled);
    w = ggml_scale(ctx0, w, 2.0f);
    cb(w, "hc_w", il);
    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

    ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);

    ggml_tensor * cur = ggml_fma(ctx0, residual, b, w);
    cb(cur, "hc_combine", il);

    return cur;"""
    assert old_comb in q4src, "Missing qwen4exp_hc_combine body anchor in build_qwen4exp.cpp"
    new_comb = """    (void)hparams;
    const int64_t nt = residual->ne[2];
    ggml_tensor * b = ggml_reshape_2d(ctx0, block_out, n_embd, nt);
    const int n_tasks = nt > 1 ? GGML_N_TASKS_MAX : 1;
    ggml_tensor * cur = ggml_map_custom3(ctx0, residual, b, inject, qwen4_hc_combine_cb, n_tasks, nullptr);
    cb(cur, "hc_combine", il);
    return cur;"""
    q4src = q4src.replace(old_comb, new_comb, 1)

    old_wboth = "    ggml_tensor * w_both = inject && nt == 1 ? w_down->view_src : nullptr;"
    if old_wboth in q4src:
        q4src = q4src.replace(
            old_wboth,
            "    ggml_tensor * w_both = inject && nt == 1 && w_down->view_src && w_down->view_src == w_inject->view_src ? w_down->view_src : nullptr;",
            1,
        )

    _write(q4_cpp, q4src)
    print("[8/9] Patched src/graphs/build_qwen4exp.cpp (fused HC combine + scale_silu)")

# 9. ggml/src/iqk/iqk_mul_mat.cpp: AVX2 DeltaNet Pass 1 + clean clamp + fused non-temporal saved_steps
iqk_mm = IK_DIR / "ggml/src/iqk/iqk_mul_mat.cpp"
iqksrc = _read(iqk_mm)
if "_mm256_stream_ps" not in iqksrc:
    old_dn = """#ifdef __AVX512F__
            for (int j = 0; j < head_dim/16; ++j) {
                v_prime[j] = out_val[j] = _mm512_setzero_ps();
            }
            for (int col = 0; col < head_dim; ++col) {
                auto k_col = _mm512_set1_ps(k_t[col]);
                auto q_col = _mm512_set1_ps(q_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto s = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    v_prime[j] = _mm512_fmadd_ps(s, k_col, v_prime[j]);
                    out_val[j] = _mm512_fmadd_ps(s, q_col, out_val[j]);
                }
            }
            auto c1 = _mm512_set1_ps(beta_val);
            auto c2 = _mm512_set1_ps(beta_val*decay);
            auto c3 = _mm512_set1_ps(decay*scale);
            auto c4 = _mm512_set1_ps(attn_score);
            for (int j = 0; j < head_dim/16; ++j) {
                auto v = _mm512_loadu_ps(v_t + 16*j);
                v_prime[j] = _mm512_sub_ps(_mm512_mul_ps(v, c1), _mm512_mul_ps(v_prime[j], c2));
                auto oval = _mm512_fmadd_ps(v_prime[j], c4, _mm512_mul_ps(out_val[j], c3));
                _mm512_storeu_ps(out_t + 16*j, oval);
            }
            auto vmin = _mm512_set1_ps(-1e6f);
            auto vmax = _mm512_set1_ps( 1e6f);
            auto vd   = _mm512_set1_ps(decay);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm512_set1_ps(k_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                    vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                    _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                }
            }
#else
            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

#ifdef __AVX2__
            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm256_set1_ps(k_t[col]);
                for (int row = 0; row < head_dim; row += 8) {
                    auto vs = _mm256_loadu_ps(state + col * head_dim + row);
                    auto vn = _mm256_loadu_ps(v_new_buf + row);
                    vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                    auto mask_l = _mm256_cmp_ps(vs, vmin, _CMP_LT_OQ);
                    auto mask_u = _mm256_cmp_ps(vs, vmax, _CMP_GT_OQ);
                    vs = _mm256_or_ps(_mm256_and_ps(mask_l, vmin), _mm256_andnot_ps(mask_l, vs));
                    vs = _mm256_or_ps(_mm256_and_ps(mask_u, vmax), _mm256_andnot_ps(mask_u, vs));
                    _mm256_storeu_ps(state + col * head_dim + row, vs);
                }
            }
#else
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    float s = state[row + col * head_dim];
                    s = decay * s + v_new_buf[row] * k_col;
                    state[row + col * head_dim] = fminf(fmaxf(s, -1e6f), 1e6f);
                }
            }
#endif
#endif

            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
        }
    }"""
    assert old_dn in iqksrc, "Missing iqk_fused_delta_net_impl anchor in iqk_mul_mat.cpp"
    new_dn = """            // QWEN4_AVX2_DELTANET_NT: AVX2 vectorized Pass 1 + fused non-temporal saved_steps
            float * this_state = (saved_steps && t + 1 < n_tokens)
                    ? (saved_steps + state_head_offset + t * state_step_stride) : nullptr;
#ifdef __AVX512F__
            for (int j = 0; j < head_dim/16; ++j) {
                v_prime[j] = out_val[j] = _mm512_setzero_ps();
            }
            for (int col = 0; col < head_dim; ++col) {
                auto k_col = _mm512_set1_ps(k_t[col]);
                auto q_col = _mm512_set1_ps(q_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto s = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    v_prime[j] = _mm512_fmadd_ps(s, k_col, v_prime[j]);
                    out_val[j] = _mm512_fmadd_ps(s, q_col, out_val[j]);
                }
            }
            auto c1 = _mm512_set1_ps(beta_val);
            auto c2 = _mm512_set1_ps(beta_val*decay);
            auto c3 = _mm512_set1_ps(decay*scale);
            auto c4 = _mm512_set1_ps(attn_score);
            for (int j = 0; j < head_dim/16; ++j) {
                auto v = _mm512_loadu_ps(v_t + 16*j);
                v_prime[j] = _mm512_sub_ps(_mm512_mul_ps(v, c1), _mm512_mul_ps(v_prime[j], c2));
                auto oval = _mm512_fmadd_ps(v_prime[j], c4, _mm512_mul_ps(out_val[j], c3));
                _mm512_storeu_ps(out_t + 16*j, oval);
            }
            auto vmin = _mm512_set1_ps(-1e6f);
            auto vmax = _mm512_set1_ps( 1e6f);
            auto vd   = _mm512_set1_ps(decay);
            if (this_state && (((uintptr_t)this_state & 63u) == 0)) {
                for (int col = 0; col < head_dim; ++col) {
                    auto vk = _mm512_set1_ps(k_t[col]);
                    for (int j = 0; j < head_dim/16; ++j) {
                        auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                        vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                        vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                        _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                        _mm512_stream_ps(this_state + col * head_dim + 16*j, vs);
                    }
                }
            } else if (this_state) {
                for (int col = 0; col < head_dim; ++col) {
                    auto vk = _mm512_set1_ps(k_t[col]);
                    for (int j = 0; j < head_dim/16; ++j) {
                        auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                        vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                        vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                        _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                        _mm512_storeu_ps(this_state + col * head_dim + 16*j, vs);
                    }
                }
            } else {
                for (int col = 0; col < head_dim; ++col) {
                    auto vk = _mm512_set1_ps(k_t[col]);
                    for (int j = 0; j < head_dim/16; ++j) {
                        auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                        vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                        vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                        _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                    }
                }
            }
#elif defined(__AVX2__) && defined(__FMA__)
            for (int row = 0; row < head_dim; row += 8) {
                _mm256_storeu_ps(v_prime + row, _mm256_setzero_ps());
                _mm256_storeu_ps(out_val + row, _mm256_setzero_ps());
            }
            for (int col = 0; col < head_dim; ++col) {
                const __m256 vk = _mm256_set1_ps(k_t[col]);
                const __m256 vq = _mm256_set1_ps(q_t[col]);
                const float * scol = state + col * head_dim;
                for (int row = 0; row < head_dim; row += 8) {
                    const __m256 vs = _mm256_loadu_ps(scol + row);
                    _mm256_storeu_ps(v_prime + row, _mm256_fmadd_ps(vs, vk, _mm256_loadu_ps(v_prime + row)));
                    _mm256_storeu_ps(out_val + row, _mm256_fmadd_ps(vs, vq, _mm256_loadu_ps(out_val + row)));
                }
            }
            const __m256 vc1 = _mm256_set1_ps(beta_val);
            const __m256 vc2 = _mm256_set1_ps(beta_val * decay);
            const __m256 vc3 = _mm256_set1_ps(decay * scale);
            const __m256 vc4 = _mm256_set1_ps(attn_score);
            for (int row = 0; row < head_dim; row += 8) {
                const __m256 vv = _mm256_loadu_ps(v_t + row);
                const __m256 vp = _mm256_loadu_ps(v_prime + row);
                const __m256 ov = _mm256_loadu_ps(out_val + row);
                const __m256 vn = _mm256_sub_ps(_mm256_mul_ps(vv, vc1), _mm256_mul_ps(vp, vc2));
                _mm256_storeu_ps(v_new_buf + row, vn);
                _mm256_storeu_ps(out_t + row, _mm256_fmadd_ps(vn, vc4, _mm256_mul_ps(ov, vc3)));
            }
            const __m256 vd   = _mm256_set1_ps(decay);
            const __m256 vmin = _mm256_set1_ps(-1e6f);
            const __m256 vmax = _mm256_set1_ps( 1e6f);
            if (this_state && (((uintptr_t)this_state & 31u) == 0)) {
                for (int col = 0; col < head_dim; ++col) {
                    const __m256 vk = _mm256_set1_ps(k_t[col]);
                    float * scol = state + col * head_dim;
                    float * tcol = this_state + col * head_dim;
                    for (int row = 0; row < head_dim; row += 8) {
                        __m256 vs = _mm256_loadu_ps(scol + row);
                        const __m256 vn = _mm256_loadu_ps(v_new_buf + row);
                        vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                        vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                        _mm256_storeu_ps(scol + row, vs);
                        _mm256_stream_ps(tcol + row, vs);
                    }
                }
            } else if (this_state) {
                for (int col = 0; col < head_dim; ++col) {
                    const __m256 vk = _mm256_set1_ps(k_t[col]);
                    float * scol = state + col * head_dim;
                    float * tcol = this_state + col * head_dim;
                    for (int row = 0; row < head_dim; row += 8) {
                        __m256 vs = _mm256_loadu_ps(scol + row);
                        const __m256 vn = _mm256_loadu_ps(v_new_buf + row);
                        vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                        vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                        _mm256_storeu_ps(scol + row, vs);
                        _mm256_storeu_ps(tcol + row, vs);
                    }
                }
            } else {
                for (int col = 0; col < head_dim; ++col) {
                    const __m256 vk = _mm256_set1_ps(k_t[col]);
                    float * scol = state + col * head_dim;
                    for (int row = 0; row < head_dim; row += 8) {
                        __m256 vs = _mm256_loadu_ps(scol + row);
                        const __m256 vn = _mm256_loadu_ps(v_new_buf + row);
                        vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                        vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                        _mm256_storeu_ps(scol + row, vs);
                    }
                }
            }
#else
            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    float s = state[row + col * head_dim];
                    s = decay * s + v_new_buf[row] * k_col;
                    state[row + col * head_dim] = fminf(fmaxf(s, -1e6f), 1e6f);
                }
            }
            if (this_state) {
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
#endif
        }
    }
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    if (saved_steps && n_tokens > 1) {
        _mm_sfence();
    }
#endif"""
    _write(iqk_mm, iqksrc.replace(old_dn, new_dn, 1))
    print("[9/9] Patched ggml/src/iqk/iqk_mul_mat.cpp (AVX2 DeltaNet + fused non-temporal saved_steps)")

# 9b. ggml/src/iqk/iqk_gemm_legacy_quants.cpp: AVX-512 Q4_0_R8 & Q5_0_R4 fallback when thread slice isn't 16/8-aligned
iqk_leg = IK_DIR / "ggml/src/iqk/iqk_gemm_legacy_quants.cpp"
if iqk_leg.exists():
    legsrc = _read(iqk_leg)
    changed_leg = False
    old_q4 = """#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q4_0_r8_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
        return;
    }
    GGML_ASSERT(nrc_x%16 == 0);"""
    new_q4 = """#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q4_0_r8_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
        return;
    }
    if (nrc_x % 16 != 0) {
        mul_mat_q4_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
        return;
    }
    GGML_ASSERT(nrc_x%16 == 0);"""
    if "if (nrc_x % 16 != 0)" not in legsrc:
        assert old_q4 in legsrc, "Missing AVX-512 mul_mat_q4_0_r8_q8_2 anchor in iqk_gemm_legacy_quants.cpp"
        legsrc = legsrc.replace(old_q4, new_q4, 1)
        changed_leg = True

    old_q5 = """#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q5_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {"""
    new_q5 = """#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q5_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else if (nrc_x % 8 != 0) {
        mul_mat_q5_0_r4_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
    } else {"""
    if "else if (nrc_x % 8 != 0)" not in legsrc:
        assert old_q5 in legsrc, "Missing AVX-512 mul_mat_q5_0_r4_q8_2 anchor in iqk_gemm_legacy_quants.cpp"
        legsrc = legsrc.replace(old_q5, new_q5, 1)
        changed_leg = True

    if changed_leg:
        _write(iqk_leg, legsrc)
        print("[9b/9] Patched ggml/src/iqk/iqk_gemm_legacy_quants.cpp (AVX-512 Q4_0_R8 & Q5_0_R4 alignment fallbacks)")
else:
    print("[9b/9] WARNING: ggml/src/iqk/iqk_gemm_legacy_quants.cpp not found; skipped AVX-512 fallbacks")

# 9c. src/unicode-data.h: explicit <cstddef> for GCC 12 (Ubuntu 22.04 / Debian 12) portability
ud_hdr = IK_DIR / "src/unicode-data.h"
if ud_hdr.exists():
    udsrc = _read(ud_hdr)
    if "<cstddef>" not in udsrc and "#include <cstdint>" in udsrc:
        _write(ud_hdr, udsrc.replace("#include <cstdint>", "#include <cstddef>\n#include <cstdint>", 1))
        print("[9c/9] Patched src/unicode-data.h (added <cstddef> for GCC 12 portability)")

# 9d. macOS (__APPLE__): enable -dple (20.3 GiB n-gram on NVMe) & -dexp (Low-RAM deferred experts) + MADV_DONTNEED
#     Upstream ik_llama.cpp guards both behind __linux__/_WIN32 even though llama-mmap.cpp already uses POSIX
#     mmap + posix_madvise(POSIX_MADV_RANDOM) + sysconf(_SC_PAGESIZE).
lsrc_mac = _read(l_cpp)
mac_changed = False
old_mac_dexp = "#ifdef __linux__\n            ml.build_expert_tensor_index(model.hparams);"
new_mac_dexp = "#if defined(__linux__) || defined(__APPLE__)\n            ml.build_expert_tensor_index(model.hparams);"
if old_mac_dexp in lsrc_mac:
    lsrc_mac = lsrc_mac.replace(old_mac_dexp, new_mac_dexp, 1)
    mac_changed = True
old_mac_dple = "#if defined(__linux__) || defined(_WIN32)\n            ml.build_ple_tensor_index();"
new_mac_dple = "#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)\n            ml.build_ple_tensor_index();"
if old_mac_dple in lsrc_mac:
    lsrc_mac = lsrc_mac.replace(old_mac_dple, new_mac_dple, 1)
    mac_changed = True
if mac_changed:
    _write(l_cpp, lsrc_mac)

mm_cpp = IK_DIR / "src/llama-mmap.cpp"
if mm_cpp.exists():
    mmsrc = _read(mm_cpp)
    old_mm_dn = "#ifdef __linux__\n        if (madvise((uint8_t *) addr + first, len, MADV_DONTNEED))"
    new_mm_dn = "#if defined(__linux__) || defined(__APPLE__)\n        if (madvise((uint8_t *) addr + first, len, MADV_DONTNEED))"
    if old_mm_dn in mmsrc:
        _write(mm_cpp, mmsrc.replace(old_mm_dn, new_mm_dn, 1))
        mac_changed = True
if mac_changed:
    print("[9d/9] Patched src/llama.cpp + src/llama-mmap.cpp (enabled macOS -dple & -dexp NVMe deferral)")

# 9e. ggml/src/iqk/iqk_common.h & src/llama-vocab.cpp: explicit <cmath>/<cstdlib> for Windows Clang/libc++
iqk_com = IK_DIR / "ggml/src/iqk/iqk_common.h"
if iqk_com.exists():
    comsrc = _read(iqk_com)
    if "#include <cmath>" not in comsrc and "#pragma once" in comsrc:
        _write(iqk_com, comsrc.replace("#pragma once", "#pragma once\n#include <cmath>", 1))
        print("[9e/9] Patched ggml/src/iqk/iqk_common.h (added <cmath> for Windows Clang/libc++ portability)")

lv_cpp = IK_DIR / "src/llama-vocab.cpp"
if lv_cpp.exists():
    lvsrc = _read(lv_cpp)
    if "#include <cstdlib>" not in lvsrc and "#include <cstring>" in lvsrc:
        _write(lv_cpp, lvsrc.replace("#include <cstring>", "#include <cstdlib>\n#include <cstring>", 1))
        print("[9f/9] Patched src/llama-vocab.cpp (added <cstdlib> for Windows Clang/libc++ portability)")

usd_cpp = IK_DIR / "src/unicode-script-data.cpp"
if usd_cpp.exists():
    usdsrc = _read(usd_cpp)
    if "#include <algorithm>" not in usdsrc:
        _write(usd_cpp, "#include <algorithm>\n" + usdsrc)
        print("[9g/9] Patched src/unicode-script-data.cpp (added <algorithm> for Windows Clang/libc++ portability)")

nm_cpp = IK_DIR / "common/ngram-mod.cpp"
if nm_cpp.exists():
    nmsrc = _read(nm_cpp)
    if "#include <algorithm>" not in nmsrc:
        _write(nm_cpp, "#include <algorithm>\n" + nmsrc)
        print("[9h/9] Patched common/ngram-mod.cpp (added <algorithm> for Windows Clang/libc++ portability)")

# 10. src/graphs/build_dflash.cpp + common/speculative-dflash-impl.h:
#     - Wire 16k Q4_0_R8 draft shortlist (18 MiB vs 272.8 MiB) into DFlash/DFlash2 output head
#       (also avoids reading MADV_DONTNEED-zeroed full output.weight when target shortlist is active).
#     - Add optional p_min confidence early-stop on the DFlash2 selector lattice so prose stops at 1-2
#       draft tokens while high-confidence code keeps full blocks (100% no-op when p_min <= 0).
df_cpp = IK_DIR / "src/graphs/build_dflash.cpp"
if df_cpp.exists():
    dfsrc = _read(df_cpp)
    if "qwen4_shortlist.h" not in dfsrc:
        dfsrc = '#include "qwen4_shortlist.h"\n' + dfsrc
        old_df_out = (
            "    GGML_ASSERT(model.output_mtp != nullptr);\n"
            "    ggml_tensor * result = build_output(lctx, ctx0, inpL, model.output_mtp, model.output_norm, cb);"
        )
        assert old_df_out in dfsrc, "Missing DFlash build_output anchor in build_dflash.cpp"
        new_df_out = (
            "    GGML_ASSERT(model.output_mtp != nullptr);\n"
            "    ggml_tensor * result = nullptr;\n"
            "    if (const char * dsl = std::getenv(\"QWEN4_DRAFT_SHORTLIST_FILE\"); dsl && dsl[0] != '\\0') {\n"
            "        ggml_tensor * d_norm = model.output_norm\n"
            "            ? llm_build_norm(ctx0, inpL, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1)\n"
            "            : inpL;\n"
            "        result = qwen4_shortlist_mm(ctx0, model.output_mtp, d_norm, true);\n"
            "    }\n"
            "    if (!result) {\n"
            "        result = build_output(lctx, ctx0, inpL, model.output_mtp, model.output_norm, cb);\n"
            "    }"
        )
        dfsrc = dfsrc.replace(old_df_out, new_df_out, 1)
        _write(df_cpp, dfsrc)
        print("[10a/11] Patched src/graphs/build_dflash.cpp (16k Q4_0_R8 draft shortlist for DFlash/DFlash2)")

df_impl = IK_DIR / "common/speculative-dflash-impl.h"
if df_impl.exists():
    disrc = _read(df_impl)
    if "qwen4_dflash2_p_min" not in disrc:
        old_lat = """                    result.push_back(dist.ids[(size_t) predecessor]);
                    proposal_dists.push_back(std::move(dist));
                } else {
                    predecessor = (int32_t) std::distance(path,
                            std::max_element(path, path + selector_top_k));
                    result.push_back((llama_token) ids[(size_t) pos * selector_top_k + predecessor]);
                }"""
        assert old_lat in disrc, "Missing DFlash2 lattice greedy anchor in speculative-dflash-impl.h"
        new_lat = """                    if (pos > 1 && params.p_min > 0.0f && dist.probs[(size_t) predecessor] < params.p_min) {
                        break;
                    }
                    result.push_back(dist.ids[(size_t) predecessor]);
                    proposal_dists.push_back(std::move(dist));
                } else {
                    // qwen4_dflash2_p_min: optional early-stop on low-confidence lattice positions
                    predecessor = (int32_t) std::distance(path,
                            std::max_element(path, path + selector_top_k));
                    if (pos > 1 && params.p_min > 0.0f) {
                        const float max_s = path[predecessor];
                        float sum_e = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum_e += std::exp(path[k] - max_s);
                        }
                        if (!(sum_e > 0.0f) || (1.0f / sum_e) < params.p_min) {
                            break;
                        }
                    }
                    result.push_back((llama_token) ids[(size_t) pos * selector_top_k + predecessor]);
                }"""
        disrc = disrc.replace(old_lat, new_lat, 1)
        _write(df_impl, disrc)
        print("[10b/11] Patched common/speculative-dflash-impl.h (DFlash2 lattice p_min early-stop)")

# 11. ggml/src/iqk/iqk_mul_mat.cpp: AVX2+FMA register-tiled Pass 1 + clean min/max clamp in
#     iqk_fused_delta_net_rows (prefill n_tokens >= 32 on AVX2 CPUs).
iqksrc = _read(iqk_mm)
if "QWEN4_AVX2_DELTANET_ROWS" not in iqksrc:
    old_dn_rows = """            std::memset(v_prime, 0, kRows*sizeof(float));
            std::memset(out_val, 0, kRows*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < kRows; ++row) {
                    const float s = S[row + col * kRows];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < kRows; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm256_set1_ps(k_t[col]);
                for (int row = 0; row < kRows; row += 8) {
                    auto vs = _mm256_loadu_ps(S + col * kRows + row);
                    auto vn = _mm256_loadu_ps(v_new_buf + row);
                    vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                    auto mask_l = _mm256_cmp_ps(vs, vmin, _CMP_LT_OQ);
                    auto mask_u = _mm256_cmp_ps(vs, vmax, _CMP_GT_OQ);
                    vs = _mm256_or_ps(_mm256_and_ps(mask_l, vmin), _mm256_andnot_ps(mask_l, vs));
                    vs = _mm256_or_ps(_mm256_and_ps(mask_u, vmax), _mm256_andnot_ps(mask_u, vs));
                    _mm256_storeu_ps(S + col * kRows + row, vs);
                }
            }"""
    if old_dn_rows in iqksrc:
        new_dn_rows = """            // QWEN4_AVX2_DELTANET_ROWS: keep kRows=32 accumulators & v_new in 8 YMM registers (zero L1 spill)
            __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
            __m256 vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
            __m256 ov0 = _mm256_setzero_ps(), ov1 = _mm256_setzero_ps();
            __m256 ov2 = _mm256_setzero_ps(), ov3 = _mm256_setzero_ps();
            for (int col = 0; col < head_dim; ++col) {
                const __m256 vk = _mm256_set1_ps(k_t[col]);
                const __m256 vq = _mm256_set1_ps(q_t[col]);
                const float * scol = S + col * kRows;
                const __m256 s0 = _mm256_loadu_ps(scol + 0);
                const __m256 s1 = _mm256_loadu_ps(scol + 8);
                const __m256 s2 = _mm256_loadu_ps(scol + 16);
                const __m256 s3 = _mm256_loadu_ps(scol + 24);
                vp0 = _mm256_fmadd_ps(s0, vk, vp0); ov0 = _mm256_fmadd_ps(s0, vq, ov0);
                vp1 = _mm256_fmadd_ps(s1, vk, vp1); ov1 = _mm256_fmadd_ps(s1, vq, ov1);
                vp2 = _mm256_fmadd_ps(s2, vk, vp2); ov2 = _mm256_fmadd_ps(s2, vq, ov2);
                vp3 = _mm256_fmadd_ps(s3, vk, vp3); ov3 = _mm256_fmadd_ps(s3, vq, ov3);
            }
            const __m256 vc1 = _mm256_set1_ps(beta_val);
            const __m256 vc2 = _mm256_set1_ps(beta_val * decay);
            const __m256 vc3 = _mm256_set1_ps(decay * scale);
            const __m256 vc4 = _mm256_set1_ps(attn_score);
            const __m256 vn0 = _mm256_fnmadd_ps(vp0, vc2, _mm256_mul_ps(_mm256_loadu_ps(v_t + 0),  vc1));
            const __m256 vn1 = _mm256_fnmadd_ps(vp1, vc2, _mm256_mul_ps(_mm256_loadu_ps(v_t + 8),  vc1));
            const __m256 vn2 = _mm256_fnmadd_ps(vp2, vc2, _mm256_mul_ps(_mm256_loadu_ps(v_t + 16), vc1));
            const __m256 vn3 = _mm256_fnmadd_ps(vp3, vc2, _mm256_mul_ps(_mm256_loadu_ps(v_t + 24), vc1));
            _mm256_storeu_ps(out_t + 0,  _mm256_fmadd_ps(vn0, vc4, _mm256_mul_ps(ov0, vc3)));
            _mm256_storeu_ps(out_t + 8,  _mm256_fmadd_ps(vn1, vc4, _mm256_mul_ps(ov1, vc3)));
            _mm256_storeu_ps(out_t + 16, _mm256_fmadd_ps(vn2, vc4, _mm256_mul_ps(ov2, vc3)));
            _mm256_storeu_ps(out_t + 24, _mm256_fmadd_ps(vn3, vc4, _mm256_mul_ps(ov3, vc3)));

            const __m256 vd   = _mm256_set1_ps(decay);
            const __m256 vmin = _mm256_set1_ps(-1e6f);
            const __m256 vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                const __m256 vk = _mm256_set1_ps(k_t[col]);
                float * scol = S + col * kRows;
                __m256 s0 = _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(_mm256_loadu_ps(scol + 0),  vd));
                __m256 s1 = _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(_mm256_loadu_ps(scol + 8),  vd));
                __m256 s2 = _mm256_fmadd_ps(vn2, vk, _mm256_mul_ps(_mm256_loadu_ps(scol + 16), vd));
                __m256 s3 = _mm256_fmadd_ps(vn3, vk, _mm256_mul_ps(_mm256_loadu_ps(scol + 24), vd));
                _mm256_storeu_ps(scol + 0,  _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0)));
                _mm256_storeu_ps(scol + 8,  _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1)));
                _mm256_storeu_ps(scol + 16, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s2)));
                _mm256_storeu_ps(scol + 24, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s3)));
            }
            (void)v_new_buf; (void)v_prime; (void)out_val;"""
        _write(iqk_mm, iqksrc.replace(old_dn_rows, new_dn_rows, 1))
        print("[11/15] Patched ggml/src/iqk/iqk_mul_mat.cpp (AVX2 register-tiled iqk_fused_delta_net_rows)")

# 12. ggml/src/iqk/iqk_mul_mat.cpp: Fix CPU GGML_ABORT crash when pooled indexer keys k->ne[1] % 32 != 0
#     (upstream ik_llama.cpp #3105: Qwen4 pooled keys have ne[1]=ceil(n_kv/4), which is only a multiple of 8,
#     causing 75% of context lengths > 2048 to crash during single-token/MTP decode when q->ne[2] < nth).
iqksrc = _read(iqk_mm)
old_idx_32 = """    if (k->ne[1] % 32 != 0) return false; // we can assume cache size is a multiple of at least 32
    int n32 = k->ne[1] / 32;

    // We have more than 1 thread per q row
    // To not make it too complicated, let's just have all threads process the same row

    int npt = (n32 + nth - 1)/nth;
    int ith_mid = nth;
    int n_this_thread = npt;
    int first = ith*npt;
    if (npt*nth > n32) {
        ith_mid = n32 - nth*(npt - 1);
        if (ith >= ith_mid) {
            --n_this_thread;
            first = ith_mid*npt + (ith - ith_mid)*n_this_thread;
        }
    }
    n_this_thread *= 32;
    first *= 32;"""
if old_idx_32 in iqksrc:
    new_idx_32 = """    // QWEN4_INDEXER_TOPK_TAIL (#3105): Qwen4 pooled indexer keys have ne[1]=ceil(n_kv/4) (multiple of 8, not 32).
    const int n_total_k = (int) k->ne[1];
    const int grain = (n_total_k % 32 == 0) ? 32 : ((n_total_k % 8 == 0) ? 8 : 1);
    const int n_chunks = n_total_k / grain;

    // We have more than 1 thread per q row
    // To not make it too complicated, let's just have all threads process the same row

    int npt = (n_chunks + nth - 1)/nth;
    int ith_mid = nth;
    int n_this_thread = npt;
    int first = ith*npt;
    if (npt*nth > n_chunks) {
        ith_mid = n_chunks - nth*(npt - 1);
        if (ith >= ith_mid) {
            --n_this_thread;
            first = ith_mid*npt + (ith - ith_mid)*n_this_thread;
        }
    }
    n_this_thread *= grain;
    first *= grain;"""
    _write(iqk_mm, iqksrc.replace(old_idx_32, new_idx_32, 1))
    print("[12/15] Patched ggml/src/iqk/iqk_mul_mat.cpp (fixed CPU iqk_indexer_topk non-32-multiple crash #3105)")

# 13. ggml/src/ggml.c: Preserve caller numactl/taskset affinity in set/clear_numa_thread_affinity (#3171)
gsrc = _read(ggml_c)
old_numa_set = """    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);"""
if old_numa_set in gsrc:
    new_numa_set = """    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    int n_intersect = 0;
    for (size_t i = 0; i < node->n_cpus; ++i) {
        if (node->cpus[i] < CPU_SETSIZE && CPU_ISSET(node->cpus[i], &g_state.numa.cpuset)) {
            CPU_SET_S(node->cpus[i], setsize, cpus);
            ++n_intersect;
        }
    }
    if (n_intersect == 0) {
        for (size_t i = 0; i < node->n_cpus; ++i) {
            CPU_SET_S(node->cpus[i], setsize, cpus);
        }
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);"""
    gsrc = gsrc.replace(old_numa_set, new_numa_set, 1)

    old_numa_clr = """    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);"""
    if old_numa_clr in gsrc:
        new_numa_clr = """    if (CPU_COUNT(&g_state.numa.cpuset) > 0) {
        int rv = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &g_state.numa.cpuset);
        if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\\n", strerror(rv));
        }
        return;
    }

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);"""
        gsrc = gsrc.replace(old_numa_clr, new_numa_clr, 1)
    _write(ggml_c, gsrc)
    print("[13/15] Patched ggml/src/ggml.c (NUMA cpuset intersection & restore #3171)")

# 14. src/graphs/build_qwen4exp.cpp: Configurable QSA dense-vs-sparse gather crossover (QWEN4_QSA_RATIO, #3174)
q4src = _read(q4_cpp)
old_qsa_3 = "    if (3*n_pad > bctx.n_kv) {"
if old_qsa_3 in q4src and "QWEN4_QSA_RATIO" not in q4src:
    new_qsa_3 = (
        "    const int qsa_min_ratio = (std::getenv(\"QWEN4_QSA_RATIO\") && std::atoi(std::getenv(\"QWEN4_QSA_RATIO\")) > 0)\n"
        "        ? std::atoi(std::getenv(\"QWEN4_QSA_RATIO\")) : 3;\n"
        "    if (qsa_min_ratio*n_pad > bctx.n_kv) {"
    )
    q4src = q4src.replace(old_qsa_3, new_qsa_3, 1)
    old_qsa_host = "int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? 3*n_pad : 8*n_pad;"
    if old_qsa_host in q4src:
        new_qsa_host = (
            "const int qsa_host_ratio = (std::getenv(\"QWEN4_QSA_RATIO\") && std::atoi(std::getenv(\"QWEN4_QSA_RATIO\")) > 0)\n"
            "                    ? std::atoi(std::getenv(\"QWEN4_QSA_RATIO\")) : 3;\n"
            "                int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? qsa_host_ratio*n_pad : 8*n_pad;"
        )
        q4src = q4src.replace(old_qsa_host, new_qsa_host, 1)
    _write(q4_cpp, q4src)
    print("[14/15] Patched src/graphs/build_qwen4exp.cpp (QWEN4_QSA_RATIO sparse-gather crossover #3174)")

# 15. common/chat-auto-parser-generator.cpp: Allow tool calls alongside response_format json_schema
#     Previously `if (has_response_format) ... else if (has_tools ...)` discarded tool parsing & banned
#     `<tool_call>` at the grammar sampler level whenever an agent sent both tools and json_schema.
ap_cpp = IK_DIR / "common/chat-auto-parser-generator.cpp"
if ap_cpp.exists():
    apsrc = _read(ap_cpp)
    old_rf_branch = """        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            parser = ctx.reasoning_parser + p.space() + p.choice({
                p.literal("```json") + p.space() + response_format + p.space() + p.literal("```"),
                response_format
            }) + p.end();
            pure_content = false;
        } else if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && jinja_caps.supports_tool_calls) {
            parser = tools.build_parser(ctx);
            pure_content = false;
        } else {"""
    if old_rf_branch in apsrc and "QWEN4_TOOLS_AND_JSON_SCHEMA" not in apsrc:
        new_rf_branch = """        // QWEN4_TOOLS_AND_JSON_SCHEMA: allow tool calls OR schema-conformant JSON when both are requested
        const bool allow_tools = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && jinja_caps.supports_tool_calls;
        if (has_response_format && allow_tools) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            auto json_reply = ctx.reasoning_parser + p.space() + p.choice({
                p.literal("```json") + p.space() + response_format + p.space() + p.literal("```"),
                response_format
            }) + p.end();
            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                parser = tools.build_parser(ctx);
            } else {
                generation_params req_inputs = inputs;
                req_inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
                parser_build_context tool_ctx(p, req_inputs);
                tool_ctx.extracting_reasoning = ctx.extracting_reasoning;
                tool_ctx.content              = ctx.content;
                tool_ctx.reasoning            = ctx.reasoning;
                tool_ctx.reasoning_parser     = ctx.reasoning_parser;
                parser = p.choice({
                    tools.build_parser(tool_ctx),
                    json_reply,
                });
            }
            pure_content = false;
        } else if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            parser = ctx.reasoning_parser + p.space() + p.choice({
                p.literal("```json") + p.space() + response_format + p.space() + p.literal("```"),
                response_format
            }) + p.end();
            pure_content = false;
        } else if (allow_tools) {
            parser = tools.build_parser(ctx);
            pure_content = false;
        } else {"""
        _write(ap_cpp, apsrc.replace(old_rf_branch, new_rf_branch, 1))
        print("[15/15] Patched common/chat-auto-parser-generator.cpp (allow tools + response_format json_schema)")
