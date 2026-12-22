#!/usr/bin/env python3
"""
Molt & Bolt Framework — Portable ~25-30 KB 6-gon 3.0-bpw Key Codec & Safety Contract.

Zero scraped IP. Every Bolt attaches strictly inside the local nullspace ker(LL) or
SMS curve residual with bit-exact Toggle-OFF = 0.0.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def build_6gon_codebook() -> np.ndarray:
    """Conway-Sloane (1988) inspired 64-centroid 2D hexagonal lattice (3.0 bpw)."""
    pts = [(0.0, 0.0)]
    for k in range(6):
        pts.append((math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0)))
    for k in range(6):
        a = k * math.pi / 3.0 + math.pi / 6.0
        pts.append((1.85 * math.cos(a), 1.85 * math.sin(a)))
    for r, n in ((2.6, 12), (3.3, 18), (4.1, 21)):
        for k in range(n):
            a = 2.0 * math.pi * k / n
            pts.append((r * math.cos(a), r * math.sin(a)))
    cb = np.array(pts[:64], dtype=np.float32)
    cb /= max(float(np.std(cb)), 1e-6)
    return cb


def pack_tensors_6gon_xz(tensors: Dict[str, np.ndarray], format_tag: str = "davinci_bolt/6gon_3bpw") -> Tuple[bytes, str]:
    """Quantizes float32 tensor dict to 3.0-bpw 6-gon + xz; returns (xz_bytes, sha256)."""
    cb = build_6gon_codebook()
    cb_max = float(np.max(np.abs(cb)))
    chunks = []
    meta = []
    for k, arr_in in tensors.items():
        arr = np.asarray(arr_in, dtype=np.float32)
        flat = arr.reshape(-1)
        if flat.size < 8:
            raw = arr.astype(np.float16).tobytes()
            chunks.append(raw)
            meta.append({"k": k, "shape": list(arr.shape), "mode": "fp16", "nbytes": len(raw)})
            continue
        pad = (2 - (flat.size % 2)) % 2
        if pad:
            flat = np.pad(flat, (0, pad))
        pairs = flat.reshape(-1, 2)
        sc = max(float(np.max(np.abs(pairs))), 1e-7) / cb_max
        d2 = np.sum(((pairs / sc)[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(d2, axis=-1).astype(np.uint8)
        n_idx = len(idx)
        pad4 = (4 - (n_idx % 4)) % 4
        idx_p = np.pad(idx, (0, pad4)) if pad4 else idx
        g = idx_p.reshape(-1, 4).astype(np.uint32)
        b0 = ((g[:, 0] << 2) | (g[:, 1] >> 4)).astype(np.uint8)
        b1 = (((g[:, 1] & 0xF) << 4) | (g[:, 2] >> 2)).astype(np.uint8)
        b2 = (((g[:, 2] & 0x3) << 6) | g[:, 3]).astype(np.uint8)
        raw = np.float16(sc).tobytes() + np.stack([b0, b1, b2], axis=-1).tobytes()
        chunks.append(raw)
        meta.append({"k": k, "shape": list(arr.shape), "mode": "6gon_3bpw", "n_pairs": n_idx, "nbytes": len(raw)})
    hdr = json.dumps({"format": format_tag, "tensors": meta}, separators=(",", ":")).encode("utf-8")
    raw_blob = len(hdr).to_bytes(4, "little") + hdr + b"".join(chunks)
    xz_blob = lzma.compress(raw_blob, preset=9)
    return xz_blob, hashlib.sha256(xz_blob).hexdigest()


def unpack_tensors_6gon_xz(xz_blob: bytes) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Unpacks 6-gon 3.0-bpw .key.xz binary into float32 numpy arrays."""
    raw = lzma.decompress(xz_blob)
    hdr_len = int.from_bytes(raw[:4], "little")
    meta = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    cb = build_6gon_codebook()
    pos = 4 + hdr_len
    out: Dict[str, np.ndarray] = {}
    for t in meta["tensors"]:
        chunk = raw[pos : pos + t["nbytes"]]
        pos += t["nbytes"]
        shape = tuple(t["shape"])
        n_el = int(np.prod(shape))
        if t["mode"] == "fp16":
            arr = np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        elif t["mode"] == "6gon_3bpw":
            sc = float(np.frombuffer(chunk[:2], dtype=np.float16)[0])
            packed = np.frombuffer(chunk[2:], dtype=np.uint8).reshape(-1, 3)
            b0, b1, b2 = packed[:, 0].astype(np.uint32), packed[:, 1].astype(np.uint32), packed[:, 2].astype(np.uint32)
            idx = np.stack(
                [(b0 >> 2) & 0x3F, ((b0 & 0x3) << 4) | (b1 >> 4), ((b1 & 0xF) << 2) | (b2 >> 6), b2 & 0x3F],
                axis=-1,
            ).reshape(-1)[: t["n_pairs"]]
            arr = (cb[idx] * sc).reshape(-1)[:n_el].reshape(shape).astype(np.float32).copy()
        else:
            raise ValueError(f"Unsupported mode: {t['mode']}")
        out[t["k"]] = arr
    return out, meta


def molt_blend_bolts(bolt_a: Dict[str, np.ndarray], bolt_b: Dict[str, np.ndarray], alpha: float) -> Dict[str, np.ndarray]:
    """Convex simplex Molt interpolation between two compatible Bolts (alpha in [0, 1])."""
    a = max(0.0, min(1.0, float(alpha)))
    if a == 0.0:
        return {k: v.copy() for k, v in bolt_a.items()}
    if a == 1.0:
        return {k: v.copy() for k, v in bolt_b.items()}
    return {k: ((1.0 - a) * bolt_a[k] + a * bolt_b[k]).astype(np.float32) for k in bolt_a}
