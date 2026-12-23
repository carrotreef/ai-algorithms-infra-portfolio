#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Neither variable substitutes for obtaining permission from the relevant rightsholder.
if [[ "${MVTEC_NONCOMMERCIAL_CONFIRMED:-}" != yes ]]; then
    echo "MVTec AD is CC BY-NC-SA 4.0. For authorized noncommercial research only; review publisher terms before confirming." >&2
    exit 2
fi
if [[ "${DINO_ONNX_LICENSE_VERIFIED:-}" != yes || ! -f .local/dino.onnx ]]; then
    echo "Historical DINO ONNX conversion license is unverified. Automatic download disabled; do not use this artifact without independently establishing permission. See README." >&2
    exit 2
fi
mkdir -p .local
cd .local
# Check the locally supplied conversion before any network request.
grep -F '  dino.onnx' ../assets.sha256 | sha256sum -c -
get() {
    if [[ ! -f "$1" ]]; then
        curl -fsSL --retry 2 --max-filesize 200000000 "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
}
for c in toothbrush bottle grid; do
    get "$c.tar.xz" "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/$c.tar.xz"
done
# dino.onnx must be a separately authorized, locally supplied artifact matching assets.sha256.
get clip.onnx https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx
sha256sum -c ../assets.sha256
for c in toothbrush bottle grid; do
    tar -xf "$c.tar.xz" --wildcards "$c/*.png"
done
