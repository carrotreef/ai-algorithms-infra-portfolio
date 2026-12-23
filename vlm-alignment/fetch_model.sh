#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
revision=6b7c523703ae26e39be4b03774966f8571c7f523
base="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/${revision}"
mkdir -p .model/onnx
for f in tokenizer.json preprocessor_config.json onnx/text_model_quantized.onnx onnx/vision_model_quantized.onnx; do
  curl --fail --location --silent --show-error --retry 2 "$base/$f" -o ".model/$f.partial"
  mv ".model/$f.partial" ".model/$f"
done
(cd .model && sha256sum -c ../model.sha256)
