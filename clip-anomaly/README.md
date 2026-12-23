# Frozen CLIP few-shot anomaly detection with synthetic defects

CPU demonstration of image anomaly scoring and coarse localization using real pretrained CLIP dual encoders. Fashion-MNIST images are real 28×28 grayscale product images, but the defects in this experiment are **synthetic 7×7 edits**, not real manufacturing anomalies. The study is not AA-CLIP, Real-IAD, a novel neural model, or a claim of industrial generalization.

## Setup

Reuse the pinned CLIP and Fashion-MNIST data downloader in the sibling [vlm-alignment](../vlm-alignment/README.md) project. All weights and image data remain local in ignored directories. Quantized CLIP ONNX model MIT upstream revision `6b7c523703ae26e39be4b03774966f8571c7f523`, official MIT Fashion-MNIST revision `b2617bb6d3ffa2e429640350f613e3291e10b141`; SHA-256 model and publisher MD5 data checks run before inference. See sibling README for provenance.

```bash
cd vlm-alignment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash fetch_model.sh
bash fetch_fashion.sh
cd ../clip-anomaly
python -m unittest -v
python benchmark.py --refs 2 --cal-pairs 2 --test-pairs 2 --knn 1 --bootstrap 10 --output smoke.json
python benchmark.py --output results/benchmark.json
python pixel_reference.py --output results/pixel_reference.json
```

## Protocol

- Exclude all 200 image IDs used in the previous vision-language alignment evaluation. Fixed seed 91 selects different original images for class-conditioned normal reference banks, calibration and test. Image IDs and split memberships are preserved in JSON. Use 10 normal references/class. Calibration classes 0–4 (T-shirt, trouser, pullover, dress, coat), held-out evaluation classes 5–9 (sandal, shirt, sneaker, bag, ankle boot), 12 and 20 source pairs/class, respectively. Each query source yields one clean view plus one altered view, both in the same partition; no original image exists across partitions. Each class is known to the evaluator at inference. This is **few-shot normal-reference anomaly detection on calibration-unseen categories**, not zero-shot open-set object recognition. Normal references for test classes are permitted by the task protocol but never used to tune the fusion.
- Defects use a randomly located foreground-anchored 7×7 erase, saturated-bright, or inverted patch. Mask exactly equals changed pixels; any no-op is rejected. Deterministic per-source RNG. These are simple pixel corruptions, not semantically realistic defects. Defect kinds balanced within each category up to one example.
- Frozen image encoder produces L2-normalized 512-dimensional embeddings. Global kNN score = mean cosine distance to nearest three normal references from the same category. Prompt score = cosine(image, anomalous class prototype) − cosine(image, normal class prototype). Three normal and three damaged text templates, average normalized text embeddings and re-normalize. **No model training or label-dependent tuning of individual score functions**; fusion is selected on the labeled calibration split as described below. Tiled method crops four 14×14 regions, separately encodes them using the same model and compares each tile to same-position normal tiles; max distance is an image score. Spatial heat map simply expands the four scores to their tile areas (coarse localization).
- Seven predeclared fusion candidates (three single methods, three equal-weight pairs, all three equally weighted). Standardize image scores using only clean calibration examples, choose highest macro AUROC on calibration categories with deterministic ties; freeze before any test encoding. Report all standalone methods and the one selected candidate; no test-set selection.
- Image AUROC and AP per test class, macro across classes, and pooled (sensitive to inter-category score offsets). Pixel AUROC and AP computed against synthetic changed-pixel masks on *both clean and altered* test views. Compare coarse tile map against flat global score broadcast as a localization-free reference. Pixel AP baseline prevalence is reported; global broadcast is not a genuine localization method. 500 paired bootstraps resample original clean/defect source pairs within each test category (class membership and reference banks fixed). Intervals are conditional on these five classes and sampled references; they do not quantify uncertainty over other categories or reference selections.

## Results

The smoke run completed in 21.42 s (2 refs and 2 pairs/class); it was checked for end-to-end functionality only and its metrics were not used as formal results. The expanded run used 100 normal reference images, 60 calibration pairs and 100 held-out test pairs (200 test views). It finished in **93.53 seconds** on the shared CPU host, 4 inference threads, batch 8; includes preprocessing, all image/text/patch embedding and 500 paired bootstraps. Six unit tests passed.

A raw-pixel reference was specified before viewing the test metrics: on the exact same final manifest and the same synthetic edits, use three-nearest same-class normal image normalized pixel RMSE, plus absolute residual to the normal median pixel template for localization. Neither is involved in CLIP fusion selection. Run `python pixel_reference.py --output results/pixel_reference.json` after the main benchmark.

### Image-level metrics

| Method | Calibration macro AUROC | Held-out macro AUROC | Held-out macro AP | Held-out pooled AUROC |
|---|---:|---:|---:|---:|
| CLIP global kNN | .6417 | .5615 | .5730 | .5552 |
| CLIP prompt | .5681 | .5775 | .5762 | .5547 |
| CLIP tile kNN | .6333 | .5800 | .6115 | .5725 |
| Calibrated fusion (global + tile) | .6611 | .5975 | .6114 | .5656 |
| Raw pixel kNN (non-CLIP reference) | — | .7105 | .6924 | .6397 |

Calibration chooses standardized global and tile scores equally; prompt receives zero weight. Fusion exceeds CLIP global macro AUROC by **0.0360**, but the source-paired bootstrap 95% percentile interval on the difference is **[-0.0123, +0.0885]**, including zero. Thus no reliable improvement is established. Fusion pooled AUROC is also lower than standalone tile's. The no-model raw-pixel baseline is substantially stronger on the small artificial task, so these results do **not** establish a benefit of pretrained CLIP over a simple baseline.

| Held-out class | CLIP global | CLIP prompt | CLIP tile | Calibrated fusion | Raw pixel kNN |
|---|---:|---:|---:|---:|---:|
| sandal | .5650 | .5575 | .4700 | .4875 | .7250 |
| shirt | .6375 | .5900 | .7650 | .8475 | .6425 |
| sneaker | .5500 | .6950 | .5500 | .5325 | .8375 |
| bag | .4975 | .5275 | .5850 | .5750 | .6900 |
| ankle boot | .5575 | .5175 | .5300 | .5450 | .6575 |

Per-class variation is large; a single better class is not a generalization claim.

### Coarse localization

| Method | Macro pixel AUROC | Macro pixel AP | Pooled pixel AUROC | Pooled pixel AP |
|---|---:|---:|---:|---:|
| CLIP global score broadcast (no spatial information) | .5309 | .0337 | .5261 | .0311 |
| CLIP tile score map (2×2) | .6412 | .0537 | .6242 | .0415 |
| Raw median pixel-template residual | .8394 | .2482 | .8414 | .2216 |

The pooled positive-pixel prevalence is .02937; all clean pixels and unchanged pixels of corrupted images are treated as negatives. The tile score retains some spatial signal versus global broadcast, but its low AP and the much stronger direct pixel residual argue against using the semantic CLIP feature space for these tiny synthetic alterations.

All class metrics, candidate calibration scores, source IDs, input provenance, and elapsed time are in `results/benchmark.json`; the matching pixel reference is in `results/pixel_reference.json`. There is no paired interval for raw-pixel versus CLIP comparison because the main CLIP bootstrap covers only the prespecified CLIP score families. A single shared seed and fixed reference set is insufficient evidence for population-level or SOTA claims.

## Limits

The task supplies class identity and same-class normal reference images; therefore it does not represent a truly unknown category without normal examples. Defects are artificial and known by construction; 7×7 edits may be easy to reveal through pixel methods yet invisible to a generic semantic embedding. The resized local 14×14 patches can lose context and the 2×2 heat map is very low resolution. The same quantized CLIP model is used for global and local scores; no full-precision control, learned adapters, training, industrial test data, or pixel ground-truth beyond simulated edits. Pixel locations are derived from a simple corruption mask, not from human annotations. This is a small single-seed conditional holdout; any advantage, especially a calibration-selected fusion, must be retested on more classes, corruption severities and genuinely independent datasets before generalization claims.

## Follow-up on real industrial inspection images

The separate [industrial anomaly benchmark](../industrial-ad/README.md) compares frozen CLIP and DINOv2 on bottle and grid test sets, under MVTec AD's noncommercial research license. This does not retroactively change the synthetic-edits results above.
