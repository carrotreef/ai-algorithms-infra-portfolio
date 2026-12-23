#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p .local
cd .local
get() {
    if [[ ! -f "$1" ]]; then
        curl -fsSL --retry 2 --max-filesize 200000000 "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
}
for c in toothbrush bottle grid; do
    get "$c.tar.xz" "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/$c.tar.xz"
done
get dino.onnx https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx
get clip.onnx https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx
sha256sum -c ../assets.sha256
for c in toothbrush bottle grid; do
    tar -xf "$c.tar.xz" --wildcards "$c/*.png"
done
