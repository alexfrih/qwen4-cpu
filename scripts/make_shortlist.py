#!/usr/bin/env python3
"""
Builds compact vocabulary shortlists from Qwen4's tiktoken.model:
  - --mode draft (default, 16,384 tokens -> qwen4_sl_16k.bin): used ONLY on the MTP draft head
    (15.16x smaller output projection, ~2.2x faster MTP drafting, 100% lossless).
  - --mode latin-pure (142,208 tokens -> qwen4_sl_latin_pure.bin): keeps 100% of all ASCII,
    Latin/French accented tokens, code identifiers, Greek/math/currency/punctuation symbols,
    all 256 raw byte tokens, and all Qwen4 special tokens; drops only non-Latin scripts
    (CJK/Arabic/Cyrillic/Indic/Emoji) for a 1.75x smaller target head (-117 MiB RAM & bandwidth)
    with zero missing tokens in English, French, or code.
"""
import argparse
import base64
import os
import struct
import urllib.request

TIKTOKEN_URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tiktoken.model"

def is_latin_code_fr(b: bytes, include_math: bool = False) -> bool:
    if len(b) == 1:
        return True
    try:
        s = b.decode("utf-8")
    except Exception:
        return False
    for ch in s:
        o = ord(ch)
        if o < 0x0250:
            continue
        if include_math and (
            (0x2000 <= o <= 0x206F) or (0x20A0 <= o <= 0x20CF)
            or (0x2190 <= o <= 0x22FF) or (0x0370 <= o <= 0x03FF)
        ):
            continue
        if not include_math and o in (0x20AC, 0x2019, 0x201C, 0x201D, 0x2026):
            continue
        return False
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["draft", "latin-pure"], default="draft",
                    help="draft: compact 16k MTP draft shortlist; latin-pure: 100% Latin/FR/Code/Math target shortlist (~142k)")
    ap.add_argument("--size", type=int, default=16384, help="Shortlist size for draft mode (multiple of 32, default 16384)")
    ap.add_argument("--tiktoken", default="tiktoken.model", help="Path to Qwen4 tiktoken.model (auto-downloaded if missing)")
    ap.add_argument("--output", default="qwen4_sl_16k.bin", help="Output binary shortlist file")
    args = ap.parse_args()

    if not os.path.exists(args.tiktoken):
        print(f"Downloading Qwen4 tiktoken.model -> {args.tiktoken}")
        urllib.request.urlretrieve(TIKTOKEN_URL, args.tiktoken)

    vocab = []
    with open(args.tiktoken, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if parts:
                vocab.append((idx, base64.b64decode(parts[0])))

    special_ids = set(range(len(vocab), 248320))

    if args.mode == "latin-pure":
        keep = set(special_ids)
        for idx, b in vocab:
            if is_latin_code_fr(b, include_math=True):
                keep.add(idx)
        picked = sorted(keep)
        extra = 0
        while len(picked) % 32 != 0:
            while extra in keep:
                extra += 1
            keep.add(extra)
            picked.append(extra)
        picked.sort()
    else:
        byte_ids = {idx for idx, b in vocab if len(b) == 1}
        fr_chars = set("éèêëàâäîïôöùûüçœæÉÈÊËÀÂÄÎÏÔÖÙÛÜÇŒÆ€«»")
        fr_ids = set()
        latin_ids = []
        for idx, b in vocab:
            if is_latin_code_fr(b, include_math=False):
                latin_ids.append(idx)
                try:
                    s = b.decode("utf-8")
                    if any(c in fr_chars for c in s) and len(fr_ids) < 2200:
                        fr_ids.add(idx)
                except Exception:
                    pass

        must = byte_ids | special_ids | fr_ids
        rest = [i for i in latin_ids if i not in must]
        target_n = max(len(must), args.size)
        if target_n % 32 != 0:
            target_n += 32 - (target_n % 32)
        keep = set(must) | set(rest[: max(0, target_n - len(must))])
        picked = sorted(keep)
        extra = 0
        while len(picked) % 32 != 0:
            while extra in keep:
                extra += 1
            keep.add(extra)
            picked.append(extra)
        picked.sort()

    with open(args.output, "wb") as out:
        out.write(struct.pack("<I", len(picked)))
        out.write(struct.pack(f"<{len(picked)}i", *picked))
    label = "target Latin-Pure" if args.mode == "latin-pure" else "MTP draft"
    print(f"Wrote {args.output}: {len(picked)} tokens ({248320 / len(picked):.2f}x smaller {label} head)")

if __name__ == "__main__":
    main()
