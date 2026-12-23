"""Fetch public assets into this directory. No auth or remote code."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

model = "https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/resolve/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c/"
data = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
files = {name: model for name in ["config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"]}
files.update({s + "-" + k + ".gz": data for s in ["train", "t10k"]
              for k in ["labels-idx1-ubyte", "images-idx3-ubyte"]})


def verify():
    hashes = json.loads(Path("assets.json").read_text())
    for name in files:
        if hashlib.sha256(Path("assets", name).read_bytes()).hexdigest() != hashes[name]["sha256"]:
            raise ValueError(name)


if __name__ == "__main__":
    Path("assets").mkdir(exist_ok=True)
    records = {}
    for name, base in files.items():
        path = Path("assets", name)
        if not path.exists():
            with urlopen(base + name, timeout=35) as stream:
                raw = stream.read()
            path.write_bytes(raw)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == "model.safetensors" and digest != "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc":
            raise ValueError(name)
        records[name] = dict(url=base + name, sha256=digest)
        print(name, path.stat().st_size, flush=True)
    if not Path("assets.json").exists():
        Path("assets.json").write_text(json.dumps(records, indent=2))
    verify()
