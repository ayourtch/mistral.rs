#!/usr/bin/env python3
"""Minimal dependency-free GGUF inspector (metadata / tensor list / f32 tensor stats).

Useful when porting a GGUF architecture: dump the metadata keys, per-layer tensor
names+shapes, and the value distribution of small f32 tensors (e.g. norm weights,
ssm_a) without pulling in the `gguf` python package or numpy.

Usage:
  gguf_inspect.py MODEL.gguf meta                 # print metadata kv pairs
  gguf_inspect.py MODEL.gguf tensors [PREFIX ...]  # tensor names/shapes/types (default: blk.0, blk.3, non-blk)
  gguf_inspect.py MODEL.gguf values NAME [NAME ...] # mean/min/max of f32 tensors

Note: candle presents GGUF tensor shapes reversed from the on-disk `ne` order
(gguf_file.rs reverses dims), so a tensor printed here as [A, B] is [B, A] in candle.
"""
import struct
import sys

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 30: "IQ4_XS",
}


def _open(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not a GGUF file"
    struct.unpack("<I", f.read(4))[0]  # version
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    return f, n_tensors, n_kv


def _read_value(f, t):
    r = f.read
    if t == 8:  # string
        ln = struct.unpack("<Q", r(8))[0]
        return r(ln).decode("utf-8", "replace")
    if t in (0, 1, 7):
        return struct.unpack("<b", r(1))[0]
    if t == 2:
        return struct.unpack("<h", r(2))[0]
    if t == 3:
        return struct.unpack("<H", r(2))[0]
    if t in (4, 5):
        return struct.unpack("<i", r(4))[0]
    if t == 6:
        return struct.unpack("<f", r(4))[0]
    if t == 9:  # array
        et = struct.unpack("<I", r(4))[0]
        ln = struct.unpack("<Q", r(8))[0]
        return [_read_value(f, et) for _ in range(ln)]
    if t in (10, 11):
        return struct.unpack("<q", r(8))[0]
    if t == 12:
        return struct.unpack("<d", r(8))[0]
    raise ValueError("unknown value type %d" % t)


def _read_kv(f, n_kv):
    kv, align = {}, 32
    for _ in range(n_kv):
        klen = struct.unpack("<Q", f.read(8))[0]
        key = f.read(klen).decode("utf-8", "replace")
        vtype = struct.unpack("<I", f.read(4))[0]
        kv[key] = _read_value(f, vtype)
    align = kv.get("general.alignment", 32)
    return kv, align


def _read_tensors(f, n_tensors):
    tensors = {}
    for _ in range(n_tensors):
        nlen = struct.unpack("<Q", f.read(8))[0]
        name = f.read(nlen).decode("utf-8", "replace")
        ndim = struct.unpack("<I", f.read(4))[0]
        shape = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndim)]
        dtype = struct.unpack("<I", f.read(4))[0]
        offset = struct.unpack("<Q", f.read(8))[0]
        tensors[name] = (shape, dtype, offset)
    return tensors


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    path, mode = sys.argv[1], sys.argv[2]
    f, n_tensors, n_kv = _open(path)
    kv, align = _read_kv(f, n_kv)

    if mode == "meta":
        for k, v in kv.items():
            if any(s in k for s in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                                    "tokenizer.ggml.token_type", "chat_template")):
                continue
            if isinstance(v, list) and len(v) > 8:
                v = "[%d items] %s..." % (len(v), v[:4])
            print(k, "=", v)
        return

    tensors = _read_tensors(f, n_tensors)

    if mode == "tensors":
        prefixes = sys.argv[3:]

        def keep(name):
            if prefixes:
                return any(name.startswith(p) for p in prefixes)
            return name.startswith("blk.0.") or name.startswith("blk.3.") or not name.startswith("blk.")

        for name, (shape, dtype, _) in tensors.items():
            if keep(name):
                print("%-44s %s %s" % (name, shape, GGML_TYPE_NAMES.get(dtype, dtype)))
        return

    if mode == "values":
        data_start = f.tell()
        data_start += (align - (data_start % align)) % align
        for name in sys.argv[3:]:
            shape, dtype, offset = tensors[name]
            if dtype != 0:
                print("%-40s (skipped: not F32, type=%s)" % (name, GGML_TYPE_NAMES.get(dtype, dtype)))
                continue
            n = 1
            for s in shape:
                n *= s
            f.seek(data_start + offset)
            arr = struct.unpack("<%df" % n, f.read(n * 4))
            print("%-40s n=%d mean=%.4f min=%.4f max=%.4f" % (
                name, n, sum(arr) / len(arr), min(arr), max(arr)))
        return

    print("unknown mode:", mode)
    print(__doc__)
    sys.exit(1)


if __name__ == "__main__":
    main()
