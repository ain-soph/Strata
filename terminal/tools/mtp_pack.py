"""tools/mtp_pack.py - plan v0.3 P6 prep: the MTP draft block as a Strata GGUF, from the BF16 tensors.

llama.cpp's qwen4exp converter drops the MTP head (`supports_mtp_export = False`), and the flyweight MTP GGUF is
no longer on this PC, so Strata packs its own from the 31 `mtp.*` tensors fetched by tools/mtp_fetch.py:

    python tools/mtp_pack.py --src Desktop/Strata/mtp-bf16 --experts q2_0 --out mtp-q2_0.gguf
    python tools/mtp_pack.py --src ... --experts q4_0 --out mtp-q4_0.gguf       (acceptance comparison arm)

Layout: dense tensors (attention, indexer, hyper-connections, shared expert, router, fc/norms) stay BF16 (F32 for
1-D norms), ~0.18 GB. The routed experts keep the checkpoint's fused layout - `gate_up_proj` [512, 1280, 2560] and
`down_proj` [512, 2560, 640], quantized along the last (input) axis - in one of:

    q2_0   64-element blocks, grid {-1, 0, 1, 2} x d. The scale is chosen per block to MINIMIZE squared error over
           that grid (the ggml reference sets d = max|w| and never uses the +2 level). Same format as the main
           model's experts, so Strata's CPU VNNI kernel and GPU hit kernel serve it unchanged. ~0.71 GB.
    q4_0   ggml reference rounding. ~1.42 GB.       iq4_nl non-linear 4-bit codebook. ~1.42 GB.
    q8_0   ggml reference. ~2.67 GB.

This is round-to-nearest, not GSQ: the plan picks the expert format by MEASURED draft acceptance (P0.3/P6), not
by this file's reconstruction error, which is reported per tensor only as a sanity check. No model runs here.

More expert formats (2026-12-05, the draft-layer quantization sweep) come from llama.cpp's own quantizers, called through
the ggml library (ggml_quantize_chunk, no importance matrix: what llama-quantize does without --imatrix):

    q4_k q5_k q6_k iq4_xs q5_0 q5_1 bf16 (bf16 = the checkpoint's bits)     and  q4_0g iq4_nlg q8_0g (ggml's versions)

`--down FMT` gives the down experts their own format.  Default: the gate/up's, or - when the down's input width (the expert
FFN width: Flash-Next 640) is not a multiple of the format's 256-value block - llama.cpp's fallback for such rows
(q4_k -> q5_0, q5_k -> q5_1, q6_k -> q8_0, iq4_xs -> iq4_nl).  The ggml library: $STRATA_GGML_LIB, else Homebrew's
libggml-base.

`--experts-from GGUF`: the routed experts as another MTP head in llama.cpp's names carries them (an unsloth head,
`blk.N.ffn_{gate,up,down}_exps.weight`), bytes unchanged: the gate and up rows of each expert are put together into the
fused gate_up layout, the down as it is.  The dense tensors still come from --src (BF16), so the head differs from the
others only in its experts.  The error report compares them with the BF16 originals.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()  # noqa: E402  (tools/strata_gguf.py)

EXPERT_TENSORS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")


class _Experts:
    """Index an expert out of a BF16 memmap as float32 on demand."""
    def __init__(self, raw):
        self.raw = raw

    def __getitem__(self, e):
        return (np.asarray(self.raw[e]).astype(np.uint32) << 16).view(np.float32)


def load_bf16(path: Path, shape: list[int]) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u2")
    if raw.size != int(np.prod(shape)):
        raise ValueError(f"{path}: {raw.size} values, expected shape {shape}")
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape)


# ------------------------------------------------------------------------------------------------ quantizers
def q2_0(w: np.ndarray) -> np.ndarray:
    """[..., n] float32 -> bytes of Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, 4 per byte)."""
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    # Candidate scales span amax/2 (the +2 level reaches the max) to amax (the ggml reference); 17 steps.
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)                                   # quantize against the STORED scale
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)          # 0..3
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def q4_0(w: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q4_0_ref: d = max / -8 (signed max), code = clamp(round(x/d + 8.5) truncated, 0, 15)."""
    x = w.reshape(-1, 32).astype(np.float32)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(x.shape[0]), idx][:, None]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.minimum(15, np.trunc(x * inv + 8.5)).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
KVALUES_IQ4NL_MIDS = 0.5 * (KVALUES_IQ4NL[:-1] + KVALUES_IQ4NL[1:])


def iq4_nl(w: np.ndarray) -> np.ndarray:
    """IQ4_NL (type 20): 32-value blocks, fp16 d + 16 packed nibble bytes mapping into KVALUES_IQ4NL."""
    x = w.reshape(-1, 32).astype(np.float32)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(x.shape[0]), idx][:, None]
    d = mx / np.float32(-127.0)
    for _ in range(2):
        inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
        q = np.searchsorted(KVALUES_IQ4NL_MIDS, x * inv).astype(np.uint8)
        qv = KVALUES_IQ4NL[q]
        denom = (qv * qv).sum(axis=1, keepdims=True)
        d = np.where(denom > 0, (x * qv).sum(axis=1, keepdims=True) / np.where(denom > 0, denom, 1.0), 0.0).astype(np.float32)
    d16 = d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.searchsorted(KVALUES_IQ4NL_MIDS, x * inv).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def q8_0(w: np.ndarray) -> np.ndarray:
    x = w.reshape(-1, 32).astype(np.float32)
    d = np.abs(x).max(axis=1, keepdims=True) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    q = np.rint(x * inv).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def dequant(kind: str, blob: np.ndarray, n: int) -> np.ndarray:
    if kind == "q2_0":
        b = blob.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
        return ((codes - 1.0) * d).reshape(-1)[:n]
    if kind == "q4_0":
        b = blob.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        q = np.concatenate([qs & 15, qs >> 4], axis=1).astype(np.float32)
        return ((q - 8.0) * d).reshape(-1)[:n]
    if kind == "iq4_nl":
        b = blob.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        q = np.concatenate([qs & 15, qs >> 4], axis=1)
        return (KVALUES_IQ4NL[q] * d).reshape(-1)[:n]
    b = blob.reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1)[:n]


QUANT = {"q2_0": (q2_0, gguf.GGMLQuantizationType.Q2_0, 64, 18),
         "q4_0": (q4_0, gguf.GGMLQuantizationType.Q4_0, 32, 18),
         "iq4_nl": (iq4_nl, gguf.GGMLQuantizationType.IQ4_NL, 32, 18),
         "q8_0": (q8_0, gguf.GGMLQuantizationType.Q8_0, 32, 34)}


# ------------------------------------------------------------------------------------------------ llama.cpp's quantizers (ggml)
_GGML = None


def ggml_lib():
    """libggml-base through ctypes: ggml_quantize_chunk(type, src f32, dst, start, nrows, n_per_row, imatrix)."""
    global _GGML
    if _GGML is None:
        import ctypes
        import os
        cands = [os.environ.get("STRATA_GGML_LIB") or "", "/opt/homebrew/lib/libggml-base.dylib", "/usr/local/lib/libggml-base.dylib",
                 "/usr/local/lib/libggml-base.so", "/usr/lib/libggml-base.so"]
        for c in cands:
            if c and Path(c).exists():
                lib = ctypes.CDLL(c)
                lib.ggml_quantize_chunk.restype = ctypes.c_size_t
                lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                                    ctypes.c_int64, ctypes.c_void_p]
                lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
                lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
                _GGML = lib
                break
        else:
            raise SystemExit("mtp_pack: no ggml library for the llama.cpp formats (set STRATA_GGML_LIB to libggml-base)")
    return _GGML


def _ggml_quant(qtype: int, block: int, block_bytes: int):
    def fn(w: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(w.reshape(-1, w.shape[-1]), dtype=np.float32)
        rows, n = x.shape
        out = np.empty(rows * (n // block) * block_bytes, dtype=np.uint8)
        lib = ggml_lib()
        if lib.ggml_quantize_requires_imatrix(qtype):
            raise SystemExit(f"mtp_pack: ggml type {qtype} needs an importance matrix")
        got = lib.ggml_quantize_chunk(qtype, x.ctypes.data, out.ctypes.data, 0, rows, n, None)
        if got != out.size:
            raise SystemExit(f"mtp_pack: ggml wrote {got} bytes, expected {out.size}")
        return out
    return fn


def _bf16_bits(w: np.ndarray) -> np.ndarray:
    """float32 values that came from BF16 -> the BF16 bits (exact: the low 16 bits are zero)"""
    return (np.ascontiguousarray(w, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(-1)


_T = gguf.GGMLQuantizationType
for _name_, _t, _blk, _bb in (("q4_k", _T.Q4_K, 256, 144), ("q5_k", _T.Q5_K, 256, 176), ("q6_k", _T.Q6_K, 256, 210),
                              ("iq4_xs", _T.IQ4_XS, 256, 136), ("q5_0", _T.Q5_0, 32, 22), ("q5_1", _T.Q5_1, 32, 24),
                              ("q4_0g", _T.Q4_0, 32, 18), ("iq4_nlg", _T.IQ4_NL, 32, 18), ("q8_0g", _T.Q8_0, 32, 34)):
    QUANT[_name_] = (_ggml_quant(int(_t), _blk, _bb), _t, _blk, _bb)
QUANT["bf16"] = (_bf16_bits, _T.BF16, 1, 2)
# llama.cpp's fallback for rows whose width is not a multiple of 256 (llama_tensor_get_type)
FALLBACK = {"q4_k": "q5_0", "q5_k": "q5_1", "q6_k": "q8_0", "iq4_xs": "iq4_nlg"}


def dequant_any(kind: str, blob: np.ndarray, n: int) -> np.ndarray:
    if kind in ("q2_0", "q4_0", "iq4_nl", "q8_0"):
        return dequant(kind, blob, n)
    if kind == "bf16":
        return (blob.view(np.uint16).astype(np.uint32) << 16).view(np.float32)[:n]
    from strata_quants import dequantize
    return np.asarray(dequantize(blob, QUANT[kind][1]), dtype=np.float32).reshape(-1)[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory written by tools/mtp_fetch.py fetch")
    ap.add_argument("--experts", choices=sorted(QUANT), default="q2_0")
    ap.add_argument("--down", choices=sorted(QUANT), help="the down experts' format (default: --experts, or llama.cpp's fallback "
                                                         "for a width that is not a multiple of its block)")
    ap.add_argument("--threads", type=int, default=8, help="experts quantized at once (the ggml formats)")
    ap.add_argument("--experts-from", help="take the routed experts from this llama.cpp-named MTP GGUF (e.g. unsloth's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-experts", type=int, default=8, help="experts per tensor used for the error report")
    a = ap.parse_args()
    src = Path(a.src)
    manifest = json.loads((src / "mtp-manifest.json").read_text())
    by_name = {t["name"]: t for t in manifest}
    ext = None
    if a.experts_from:
        r = gguf.GGUFReader(a.experts_from)
        ext = {}
        for t in r.tensors:
            for part in ("gate", "up", "down"):
                if t.name.endswith(f".ffn_{part}_exps.weight"):
                    ext[part] = t
        if set(ext) != {"gate", "up", "down"} or ext["gate"].tensor_type != ext["up"].tensor_type:
            raise SystemExit(f"{a.experts_from}: no ffn_gate/up/down_exps of one gate/up type")
    fmt_of = {EXPERT_TENSORS[0]: a.experts}
    dn_width = by_name[EXPERT_TENSORS[1]]["shape"][-1]
    dn = a.down or a.experts
    if not a.down and dn_width % QUANT[dn][2]:
        dn = FALLBACK.get(dn, dn)
    fmt_of[EXPERT_TENSORS[1]] = dn
    w = gguf.GGUFWriter(a.out, "qwen4exp-mtp")
    w.add_string("strata.mtp.source", "Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors")
    w.add_string("strata.mtp.source_sha256", hashlib.sha256(
        json.dumps({t["name"]: t["sha256"] for t in manifest}, sort_keys=True).encode()).hexdigest())
    if ext is not None:
        w.add_string("strata.mtp.expert_format", "from " + Path(a.experts_from).name)
    else:
        w.add_string("strata.mtp.expert_format", a.experts if dn == a.experts else f"{a.experts}/{dn}")
    qdesc = {"q2_0": "per-block MSE scale search", "iq4_nl": "IQ4_NL least-squares scale search", "bf16": "none (the checkpoint's BF16)"}
    w.add_string("strata.mtp.expert_quantizer", "; ".join(sorted({qdesc.get(f, "ggml reference" if f in ("q4_0", "q8_0") else
                                                                  "llama.cpp ggml_quantize_chunk, no imatrix") for f in (a.experts, dn)})))
    report = []
    for t in sorted(manifest, key=lambda t: t["name"]):
        name, shape = t["name"], t["shape"]
        t0 = time.time()
        if name in EXPERT_TENSORS and ext is not None:
            raw = np.memmap(src / t["file"], dtype="<u2", mode="r", shape=tuple(shape))
            x = _Experts(raw)
            ne = shape[0]
            if name == EXPERT_TENSORS[0]:
                g, u = (np.asarray(ext[k].data).reshape(ne, -1) for k in ("gate", "up"))
                blob = np.concatenate([g, u], axis=1).reshape(-1)
                qt = ext["gate"].tensor_type
            else:
                blob = np.asarray(ext["down"].data).reshape(-1)
                qt = ext["down"].tensor_type
            per = blob.size // ne
            errs = []
            from strata_quants import dequantize
            for e in range(min(a.check_experts, ne)):
                ref = x[e].reshape(-1)
                got = np.asarray(dequantize(blob[e * per:(e + 1) * per].copy(), qt), dtype=np.float32).reshape(-1)[:ref.size]
                errs.append(float(np.sqrt(((got - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-12)))
            bs, bb = gguf.GGML_QUANT_SIZES[qt]
            w.add_tensor(name, blob, raw_shape=list(shape[:-1]) + [shape[-1] // bs * bb], raw_dtype=qt)
            report.append({"tensor": name, "format": gguf.GGMLQuantizationType(qt).name.lower() + " (from " + Path(a.experts_from).name + ")",
                           "bytes": int(blob.size), "relative_rms_error_first_experts": round(float(np.mean(errs)), 5),
                           "seconds": round(time.time() - t0, 1)})
        elif name in EXPERT_TENSORS:
            # Streamed one expert at a time from a read-only view: the fused gate_up tensor alone is 6.7 GB as
            # float32, so it is never materialized whole.
            kind = fmt_of[name]
            fn, qtype, block, block_bytes = QUANT[kind]
            raw = np.memmap(src / t["file"], dtype="<u2", mode="r", shape=tuple(shape))
            x = _Experts(raw)
            if shape[-1] % block:
                raise ValueError(f"{name}: inner dim {shape[-1]} not a multiple of {block} ({kind}); give --down")
            if kind in ("q2_0", "q4_0", "iq4_nl", "q8_0"):
                parts = [fn(x[e]) for e in range(shape[0])]            # one expert at a time bounds memory
            else:                                                      # ggml releases the GIL: experts in parallel
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max(1, a.threads)) as ex:
                    parts = list(ex.map(lambda e: fn(x[e]), range(shape[0])))
            blob = np.concatenate(parts)
            errs = []
            for e in range(min(a.check_experts, shape[0])):
                ref = x[e].reshape(-1)
                got = dequant_any(kind, parts[e], ref.size)
                errs.append(float(np.sqrt(((got - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-12)))
            # the writer takes the quantized bytes with the ELEMENT shape; ggml order is innermost-first.
            if kind == "bf16":
                w.add_tensor(name, blob.view(np.uint16).reshape(shape), raw_dtype=qtype)
            else:
                w.add_tensor(name, blob, raw_shape=list(shape[:-1]) + [shape[-1] // block * block_bytes], raw_dtype=qtype)
            report.append({"tensor": name, "format": kind, "bytes": int(blob.size),
                           "relative_rms_error_first_experts": round(float(np.mean(errs)), 5),
                           "seconds": round(time.time() - t0, 1)})
        elif len(shape) == 1:
            x = load_bf16(src / t["file"], shape)
            w.add_tensor(name, x.astype(np.float32))
            report.append({"tensor": name, "format": "F32", "bytes": x.size * 4})
        else:
            bf = np.fromfile(src / t["file"], dtype="<u2").reshape(shape)
            w.add_tensor(name, bf, raw_dtype=gguf.GGMLQuantizationType.BF16)
            report.append({"tensor": name, "format": "BF16", "bytes": bf.size * 2})
        print(f"{name}: {report[-1]['format']} {report[-1]['bytes'] / 1e6:.1f} MB", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    total = sum(r["bytes"] for r in report)
    Path(a.out + ".report.json").write_text(json.dumps({"total_bytes": total, "tensors": report}, indent=1))
    print(f"wrote {a.out}: {total / 1e9:.3f} GB of tensor data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
