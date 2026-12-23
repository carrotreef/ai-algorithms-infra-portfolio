# Pretrained CLIP: offline zero-shot vision-language alignment

A reproducible CPU inference experiment with actual pretrained OpenAI CLIP ViT-B/32 encoders converted to quantized ONNX by Xenova. It measures class-prompt sensitivity and bidirectional class/image retrieval across two small grayscale datasets. This is an **AI-assisted educational benchmark**, not CLIP training, a generative VLM, novel architecture, or proof of production performance.

## Data, model, and environment

- Model: [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32), MIT model-card license, pinned revision `6b7c523703ae26e39be4b03774966f8571c7f523`, both quantized text and vision ONNX graphs; base [OpenAI CLIP](https://github.com/openai/CLIP). Hashes of the fetched artifacts in `model.sha256`.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), official test split, MIT; fixed upstream commit `b2617bb6d3ffa2e429640350f613e3291e10b141`. Verify the publisher's MD5 for compressed IDX files before decoding.
- [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), loaded through its installed package; 1,797 grayscale 8×8 digits. Source: Alpaydin, E. & Kaynak, C. (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment uses the scikit-learn bundled subset; the image files are not redistributed.
- No images, model weights, or environment are included in this source-only repository. The scripts download them locally. External assets retain their original terms.
- Python 3.12, dependency versions pinned in requirements.txt. GPU not required. No cloud inference or external API.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash fetch_model.sh
bash fetch_fashion.sh
python -m unittest -v
python evaluate.py --output results/benchmark.json
python fashion.py --output results/fashion.json
```

## Protocol

Images are converted to RGB and resized using bicubic interpolation to 224×224; CLIP image processor normalization is read from the pinned configuration. The tokenizer uses its own BPE vocabulary, start/end tokens, padding and attention masks with a 77-token limit. Both encoders return 512-dimensional embeddings, independently L2-normalized. Cosine similarity matches each image to each of ten class texts. Prompt fusion averages normalized per-template text embeddings and re-normalizes them before similarity. Text-to-image ranking treats every image sharing the query's class as a relevant item; macro AP averages the ten class APs. That is not sentence-level caption matching.

Select the evaluation subset once with seed 42: digits 12 images/class (120 total, remaining 1,677 only for supervised pixel-centroid baseline); Fashion-MNIST 20 images/class (200 total sampled from the official 10,000-image test set). Indices and per-class counts are saved, with identical images reused across prompt arms. Neither dataset is used to fit any CLIP weights or choose thresholds. These class-stratified subsets are intentionally small; they are not full official benchmark results. Prompt templates are specified in source; report all arms, not only the best.

## Actual CPU measurements

Quantized ONNX; four inference threads, batch of four. Seed 42. Accuracy equals balanced accuracy on these class-balanced subsets.

| Dataset | Text prompts | Top-1 | Macro text→image AP |
|---|---|---:|---:|
| Digits | bare numeric | 0.1167 | 0.1646 |
| Digits | handwritten digit word | 0.1250 | 0.1584 |
| Digits | three-template ensemble | 0.0417 | 0.1551 |
| Digits | supervised pixel-centroid reference | 0.8833 | 0.8883* |
| Fashion-MNIST | bare class | 0.5250 | 0.5083 |
| Fashion-MNIST | photo class | 0.5550 | 0.5016 |
| Fashion-MNIST | three-template ensemble | 0.5650 | 0.5018 |

*For the pixel baseline, macro AP ranks images by distance to a supervised class centroid, not a text embedding. It uses dataset training labels, so is not an equivalent zero-shot method. Uniform random top-1 expectation is 10%.

Original runs: digits image encoding took 6.01 seconds for 120 images; Fashion-MNIST 14.51 seconds for 200 images. This timing includes image preprocessing and ONNX vision inference, not text encoding or model initialization; exact setup and image times are in JSON. Hardware is a shared CPU host, so do not extrapolate to GPU performance.

The clothing prompts improved Fashion-MNIST top-1 by 4 percentage points from bare class to ensemble, but macro retrieval AP fell slightly. Digits were near chance (the ensemble was worse), despite the supervised centroid being strong. This demonstrates why domain match, prompt choice, metric choice, and a non-neural baseline matter. It **does not** prove that prompt ensembling generally improves VLMs, that quantization caused the digits result, or that CLIP fails on every handwritten-digit task. The experiment does not include a full-precision CLIP arm; attribution to quantization versus domain shift is not possible. No fine-tuning or prompt post-selection claimed.

## Artifacts and verification

`results/benchmark.json` and `results/fashion.json` include the measured metrics, class confusion matrices, split IDs, and provenance. Unit tests cover deterministic disjoint splits, metric sanity, embedding normalization, image pre-processing, baseline and optional local Fashion-MNIST file/header checks. CLI end-to-end inference verified both ONNX encoders on the CPU. Next steps: larger untouched test set, bootstrapped confidence intervals, paired full-precision vs quantized comparisons, a held-out natural-image dataset, and retrieval with true independent image-caption pairs.
