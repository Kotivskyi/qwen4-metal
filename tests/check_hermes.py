"""Compare every Metal LoRA update with a NumPy reference on the same weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "tools"))
from hermes import FILES, HERE, check


def rounded(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    out = (bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return out.view("<f4")


def main():
    if not __debug__:
        raise RuntimeError("Run tests without -O")
    for filename in FILES:
        check(HERE / filename)
    binary = ROOT / "build" / "test-hermes"
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d)
        for name in FILES:
            (dest/name).write_bytes((HERE/name).read_bytes())
        for name in FILES:
            original = (dest/name).read_bytes()
            (dest/name).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            result = subprocess.run([binary,d], capture_output=True)
            assert result.returncode == 2 and b"digest" in result.stderr, result.stderr
            (dest/name).write_bytes(original)
    raw = (HERE / "adapter_model.safetensors").read_bytes()
    length = int.from_bytes(raw[:8],"little")
    header = json.loads(raw[8:8+length])
    def matrix(key):
        desc = header[key]
        start, end = desc["data_offsets"]
        return rounded(np.frombuffer(raw[8+length+start:8+length+end],"<f4").reshape(desc["shape"]))
    stream = subprocess.check_output([binary,HERE])
    values = (np.frombuffer(stream,"<u2").astype("<u4") << 16).view("<f4")
    offset = 0
    errors = []
    for rows in (1,8,33):
        for layer in range(3,40,4):
            for proj in "qkvo":
                key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}_proj.lora_"
                a,b = matrix(key+"A.weight"),matrix(key+"B.weight")
                x = ((np.arange(rows*a.shape[1])*71+13)%101-50).reshape(rows,-1).astype("f")/64
                n = rows*b.shape[0]
                base = (np.arange(n)%13-6).reshape(rows,-1).astype("f")/128
                update = 2 * rounded(x @ a.T) @ b.T
                expected = rounded(base + update)
                result = values[offset:offset+n].reshape(rows,-1)
                offset += n
                error = np.linalg.norm(result-expected) / max(np.linalg.norm(update), 1e-8)
                assert np.isfinite(result).all() and error < 0.01, (key, rows, error)
                errors.append(float(error))
    assert offset == len(values) and len(errors) == 120
    print(json.dumps(dict(projections=40, rows=[1,8,33], checks=len(errors),
                          values=offset, worst_relative_error=max(errors), corrupt_files_rejected=2)))


if __name__ == "__main__":
    main()
