#!/usr/bin/env python3
"""Compare a PyTorch zip checkpoint (.pt) with a .safetensors file without unpickling anything.

Run as: python3 -I tools/dev/verify_pt_vs_safetensors.py MODEL.pt MODEL.safetensors [--json OUT.json]

The .pt `data.pkl` is only disassembled with `pickletools.genops` and replayed by a small
symbolic stack machine. No global is imported or called, and `torch` is never used. Only the
opcodes and globals of a plain `OrderedDict` of `_rebuild_tensor_v2` tensors are accepted; any
other opcode or global aborts the run. For every tensor, the raw bytes in the zip's storage
entry are hashed and compared with the same-named tensor in the safetensors file.
The safetensors side reads metadata and bytes through the `safetensors` library (numpy
framework, 0.6 or newer for the C64 complex dtype) and cross-checks them against the header offsets.

Exit code 0 only if every tensor matches and no tensor is missing on either side.
"""
import argparse
import hashlib
import json
import pickletools
import struct
import sys
import zipfile
from collections import Counter

STORAGE_DTYPE = {  # torch storage class -> (safetensors dtype, itemsize)
    "DoubleStorage": ("F64", 8), "FloatStorage": ("F32", 4), "HalfStorage": ("F16", 2),
    "BFloat16Storage": ("BF16", 2), "LongStorage": ("I64", 8), "IntStorage": ("I32", 4),
    "ShortStorage": ("I16", 2), "ComplexFloatStorage": ("C64", 8), "CharStorage": ("I8", 1), "ByteStorage": ("U8", 1), "BoolStorage": ("BOOL", 1),
}
ALLOWED_GLOBALS = {"torch._utils _rebuild_tensor_v2", "collections OrderedDict"}


class Glob:
    def __init__(self, name):
        self.name = name


class Storage:
    def __init__(self, cls, key, location, numel):
        self.cls, self.key, self.location, self.numel = cls, key, location, numel


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


def parse_pickle(data):
    """Replay data.pkl symbolically. Returns {tensor_name: Tensor} and a Counter of opcodes."""
    stack, marks, memo, ops = [], [], {}, Counter()
    seen_globals = set()
    for op, arg, _pos in pickletools.genops(data):
        n = op.name
        ops[n] += 1
        if n == "PROTO" or n == "STOP":
            continue
        elif n == "EMPTY_DICT":
            stack.append({})
        elif n == "EMPTY_TUPLE":
            stack.append(())
        elif n in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = stack[-1]
        elif n == "BINGET" or n == "LONG_BINGET":
            stack.append(memo[arg])
        elif n == "MARK":
            marks.append(len(stack))
        elif n in ("BINUNICODE", "SHORT_BINUNICODE"):
            stack.append(arg)
        elif n in ("BININT", "BININT1", "BININT2"):
            stack.append(arg)
        elif n == "NEWFALSE":
            stack.append(False)
        elif n == "NEWTRUE":
            stack.append(True)
        elif n == "GLOBAL":
            if arg not in ALLOWED_GLOBALS and not (arg.startswith("torch ") and arg.endswith("Storage")):
                raise SystemExit(f"refused: unexpected pickle global {arg!r}")
            seen_globals.add(arg)
            stack.append(Glob(arg))
        elif n == "TUPLE":
            m = marks.pop()
            items = tuple(stack[m:])
            del stack[m:]
            stack.append(items)
        elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
            k = int(n[-1])
            items = tuple(stack[-k:])
            del stack[-k:]
            stack.append(items)
        elif n == "BINPERSID":
            pid = stack.pop()
            if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage" and isinstance(pid[1], Glob)):
                raise SystemExit(f"refused: unexpected persistent id {pid!r}")
            stack.append(Storage(pid[1].name.split()[1], pid[2], pid[3], pid[4]))
        elif n == "REDUCE":
            args = stack.pop()
            fn = stack.pop()
            if not isinstance(fn, Glob):
                raise SystemExit("refused: REDUCE on a non-global")
            if fn.name == "collections OrderedDict" and args == ():
                stack.append({})
            elif fn.name == "torch._utils _rebuild_tensor_v2":
                storage, offset, size, stride = args[:4]
                if not isinstance(storage, Storage):
                    raise SystemExit("refused: tensor without storage")
                stack.append(Tensor(storage, offset, size, stride))
            else:
                raise SystemExit(f"refused: REDUCE of {fn.name}")
        elif n == "SETITEMS":
            m = marks.pop()
            items = stack[m:]
            del stack[m:]
            d = stack[-1]
            for i in range(0, len(items), 2):
                d[items[i]] = items[i + 1]
        else:
            raise SystemExit(f"refused: unexpected pickle opcode {n}")
    result = stack[-1]
    if not isinstance(result, dict):
        raise SystemExit("refused: top-level object is not a dict")
    return result, ops, seen_globals


def numel(size):
    n = 1
    for s in size:
        n *= s
    return n


def contiguous(size, stride):
    expect, ok = 1, True
    for s, st in zip(reversed(size), reversed(stride)):
        if s != 1 and st != expect:
            ok = False
        expect *= s
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pt")
    ap.add_argument("safetensors")
    ap.add_argument("--json", help="write a per-tensor report here")
    a = ap.parse_args()

    from safetensors import safe_open

    z = zipfile.ZipFile(a.pt)
    names = z.namelist()
    prefix = names[0].split("/")[0]
    pkl = z.read(f"{prefix}/data.pkl")
    state, ops, seen_globals = parse_pickle(pkl)
    print(f"zip entries: {len(names)}, prefix {prefix!r}, data.pkl {len(pkl)} bytes")
    print(f"pickle opcodes: {dict(ops)}")
    print(f"pickle globals: {sorted(seen_globals)}")
    print(f"tensors in .pt: {len(state)}")

    # safetensors header, parsed directly for offsets
    with open(a.safetensors, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
    meta = header.pop("__metadata__", None)
    base = 8 + hlen

    st_f = open(a.safetensors, "rb")
    report, bad = [], []
    problems = Counter()
    with safe_open(a.safetensors, framework="numpy") as sf:
        st_keys = set(sf.keys())
        if st_keys != set(header):
            raise SystemExit("safetensors library and header disagree on keys")
        for name, t in state.items():
            row = {"name": name, "shape": list(t.size)}
            if name not in st_keys:
                row["status"] = "missing_in_safetensors"
                problems["missing_in_safetensors"] += 1
                report.append(row)
                continue
            if t.storage.cls not in STORAGE_DTYPE:
                row["status"] = "unsupported_storage:" + t.storage.cls
                problems["unsupported_storage"] += 1
                report.append(row)
                continue
            dt, isz = STORAGE_DTYPE[t.storage.cls]
            nbytes = numel(t.size) * isz
            if not contiguous(t.size, t.stride):
                row["status"] = "non_contiguous"
                problems["non_contiguous"] += 1
                report.append(row)
                continue
            raw = z.read(f"{prefix}/data/{t.storage.key}")
            if len(raw) != t.storage.numel * isz:
                row["status"] = "storage_size_mismatch"
                problems["storage_size_mismatch"] += 1
                report.append(row)
                continue
            lo = t.offset * isz
            pt_bytes = raw[lo:lo + nbytes]
            h_pt = hashlib.sha256(pt_bytes).hexdigest()

            sl = sf.get_slice(name)
            st_dt, st_shape = sl.get_dtype(), list(sl.get_shape())
            b, e = header[name]["data_offsets"]
            st_f.seek(base + b)
            st_bytes = st_f.read(e - b)
            h_st = hashlib.sha256(st_bytes).hexdigest()
            h_lib = None
            if st_dt in ("F32", "F16", "F64", "I64", "I32", "I16", "I8", "U8", "BOOL", "C64"):
                h_lib = hashlib.sha256(sf.get_tensor(name).tobytes()).hexdigest()
            row.update(dtype_pt=dt, dtype_st=st_dt, bytes=nbytes, sha256_pt=h_pt, sha256_st=h_st)
            if st_dt != dt:
                row["status"] = "dtype_differs"
            elif st_shape != list(t.size):
                row["status"] = "shape_differs"
            elif h_pt != h_st or (h_lib is not None and h_lib != h_st):
                row["status"] = "bytes_differ"
            else:
                row["status"] = "match"
            problems[row["status"]] += 1
            report.append(row)
        extra = sorted(st_keys - set(state))
    st_f.close()

    matched = problems.get("match", 0)
    print(f"safetensors tensors: {len(header)}; metadata: {meta}")
    print(f"statuses: {dict(problems)}")
    print(f"only in safetensors: {len(extra)} {extra[:10]}")
    print(f"MATCH {matched}/{len(state)} tensors byte-exact; total bytes compared "
          f"{sum(r.get('bytes', 0) for r in report if r['status'] == 'match')}")
    bad = [r for r in report if r["status"] != "match"]
    for r in bad[:20]:
        print("  not matching:", r["name"], r["status"], r.get("dtype_pt"), r.get("dtype_st"), r["shape"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"matched": matched, "tensors_pt": len(state), "tensors_st": len(header),
                       "only_in_safetensors": extra, "tensors": report}, f, indent=1)
    return 0 if not bad and not extra else 1


if __name__ == "__main__":
    sys.exit(main())
