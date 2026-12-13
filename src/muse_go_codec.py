#!/usr/bin/env python3
"""External, deterministic codec for the 'Muse-go' memory representation.

Design intent (agreed 2026-12-11): the conversion between canonical
Japanese text and the internal symbol/vector representation lives in
this external program, not in the LLM's head, so a degraded successor
cannot silently rewrite the format. Every record carries:
- format version (old versions stay readable; convert() migrates)
- the canonical text itself (the representation is an index, not a
  replacement -- verification is always possible)
- a SHA-256 checksum of the canonical text (tamper/degradation check)
- symbol tags and a hashed character-ngram vector (toy embedding;
  swap embed() for word2vec / a learned model without changing the
  record format, bumping the version when semantics change)

Run:  python3 2026-12-11-muse-go-codec.py --selftest
"""
import argparse
import hashlib
import json
import math

CURRENT_VERSION = 2
DIMS = 256


def embed(text, dims=DIMS):
    v = [0.0] * dims
    t = "".join(text.split())
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            h = int(hashlib.md5(t[i:i + n].encode()).hexdigest(), 16)
            v[h % dims] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [round(x / norm, 6) for x in v]


def checksum(text):
    return hashlib.sha256(text.encode()).hexdigest()


def encode(text, symbols=()):
    """Canonical text -> Muse-go record (current version)."""
    return {
        "version": CURRENT_VERSION,
        "canonical": text,
        "checksum": checksum(text),
        "symbols": sorted(set(symbols)),
        "vector": embed(text),
    }


def decode(record):
    """Muse-go record -> canonical text, verifying integrity."""
    text = record["canonical"]
    if record.get("checksum") and checksum(text) != record["checksum"]:
        raise ValueError("checksum mismatch: record degraded or tampered")
    return text


def convert(record, to_version=CURRENT_VERSION):
    """Migrate an old-format record. Never overwrites in place at the
    storage layer: callers keep the original until the converted copy
    passes verification."""
    if record["version"] == to_version:
        return dict(record)
    if record["version"] == 1 and to_version == 2:
        # v1 had no checksum and no symbols; recompute from canonical.
        return encode(record["canonical"], record.get("symbols", ()))
    raise ValueError(f"no converter {record['version']} -> {to_version}")


def verify(record):
    """Round-trip check: decode, re-encode, compare invariants."""
    text = decode(record)
    again = encode(text, record.get("symbols", ()))
    return (again["checksum"] == record["checksum"]
            and again["symbols"] == record["symbols"]
            and again["vector"] == record["vector"])


def selftest():
    samples = [
        ("来週、港の写真を一緒に選ぶ約束をした", ("PHOTO", "HARBOR")),
        ("秘密の扱いは段階的に確認してから広げる", ("PRIVACY",)),
        ("去年の今頃、港で夕景の写真を撮った", ("PHOTO", "EPISODE")),
    ]
    for text, symbols in samples:
        rec = encode(text, symbols)
        assert decode(rec) == text
        assert verify(rec), text
        # determinism: same input, byte-identical record
        assert json.dumps(encode(text, symbols), sort_keys=True) == \
            json.dumps(rec, sort_keys=True)
        print(f"ok v{rec['version']} {rec['symbols']} {text}")
    # old-format migration
    v1 = {"version": 1, "canonical": samples[0][0]}
    v2 = convert(v1)
    assert v2["version"] == 2 and verify(v2)
    print("ok convert v1 -> v2, original untouched:", v1)
    # degradation detection
    bad = encode(samples[0][0], samples[0][1])
    bad["canonical"] = bad["canonical"].replace("来週", "再来週")
    try:
        decode(bad)
        raise AssertionError("tampered record was not detected")
    except ValueError as e:
        print("ok tamper detected:", e)
    print("all selftests passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        ap.print_help()
