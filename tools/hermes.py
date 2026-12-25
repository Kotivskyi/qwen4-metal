"""Fetch the supported Hermes PEFT adapter without touching the model shards."""
from pathlib import Path
import hashlib
import subprocess
import tempfile

REV = "0f0d06794234584b0427724456b676bf9094c340"
URL = f"https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted/resolve/{REV}"
HERE = Path(__file__).resolve().parents[1] / ".weights" / "hermes"
FILES = {
    "adapter_config.json": "3e189e648261bbbc10beaf49ab8ebd7929da41f4af405554015d9e9be43ae388",
    "adapter_model.safetensors": "d84015372ade6942268be528ddaaeaece42958905de8b94c9bd34e41fdad3588",
}


def check(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[path.name]:
        raise ValueError(f"{path} differs from the pinned Hermes release")


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        for name in FILES:
            dest = HERE / name
            if not dest.exists():
                incoming = Path(tmp) / name
                subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                                "--output", incoming, f"{URL}/{name}"], check=True)
                check(incoming)
                incoming.replace(dest)
            check(dest)
            print("Verified", name)


if __name__ == "__main__":
    main()
