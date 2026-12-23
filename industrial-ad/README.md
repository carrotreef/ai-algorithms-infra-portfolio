# Does spatial matching help industrial anomaly detection?

A CPU study on real inspection images with ten normal references per category.
The comparison carries the [CLIP tile baseline](../clip-anomaly/benchmark.py)
from synthetic edits to MVTec AD and changes one matching rule within DINOv2.

## Results on 161 test images

| Category | Matching | Image AUROC | Image AP | Pixel AUROC | Pixel AP | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| bottle | clip aligned | 0.9786 | 0.9942 | 0.8123 | 0.1683 | 1/20 | 4/63 |
| bottle | dino aligned | 0.9881 | 0.9958 | 0.9772 | 0.6708 | 1/20 | 0/63 |
| bottle | dino any | 0.9929 | 0.9977 | 0.9782 | 0.6886 | 2/20 | 1/63 |
| grid | clip aligned | 0.7527 | 0.9156 | 0.6131 | 0.0137 | 6/21 | 20/57 |
| grid | dino aligned | 0.9741 | 0.9906 | 0.9750 | 0.2585 | 1/21 | 6/57 |
| grid | dino any | 0.9925 | 0.9976 | 0.9785 | 0.2601 | 0/21 | 1/57 |

**Bottle.** CLIP missed three contamination cases and one small break.
Aligned DINO caught all defects with one false alarm. Searching anywhere
improved ranking slightly but missed one contamination case and flagged
two normals. A higher AUROC did not yield a better calibrated operating point.

**Grid.** CLIP missed 8/12 bent and 6/11 thread cases. Aligned DINO missed
two bends, three glue defects and one thread. Searching anywhere left one
glue miss. Repeated texture may make absolute position less informative,
though the larger candidate pool also changes the score distribution.
Only 0.69% of grid pixels are positive (bottle 5.78%). Even at 0.979 pixel
AUROC, grid AP reaches only 0.260. Fine boundaries remain unresolved.

With 20–21 test normals per category, one false alarm moves the rate by
roughly five percentage points. This single reference draw supports no
claim about stable production thresholds or other categories.

**Cost.** Xeon Platinum 8573C, CPUExecutionProvider, three intra-op threads,
one OpenBLAS thread. The formal process took 82.76 s and peaked at 754 MiB
RSS, excluding downloads and extraction. Across 221 images including
references and calibration, four-view CLIP features took 42.75 s versus
20.93 s for one-pass DINO. Reusing DINO features, matching took 0.053 s
aligned versus 1.365 s anywhere. These are batch experiment timings.

## Reproduce (historical DINO experiment; downloading is gated)

The exact historical third-party DINO ONNX conversion at revision `8b1f705a3a7f6f062f6bdd21986c1583d3ef105d` did not expose a license in the reviewed model card. The upstream DINO model is Apache-2.0, but that alone does not verify this conversion. Automatic fetching of the conversion is disabled. Do not download/reuse it until permission is independently established; the hash in `assets.sha256` is provenance, not permission. A separately authorized matching artifact may be placed at `.local/dino.onnx`; do not set the verification variable merely to bypass the guard. Alternatively, convert verified official Apache-2.0 DINOv2 weights locally using approved tooling/terms and document a fresh artifact hash and fresh experiment; such a replacement is not an exact reproduction of the saved results and has not been tested. Do not use this subproject for commercial demonstrations or deployment on MVTec data without separate permission. Existing numerical results are preserved as historical records, not a license to the data or weights.

Linux, Python 3.12, GNU tar, curl, sha256sum. From the repository root:

```bash
cd industrial-ad
python -m venv .local/venv
source .local/venv/bin/activate
pip install -r ../vlm-alignment/requirements.txt scipy==1.17.0
export OPENBLAS_NUM_THREADS=1
## Only after independent permission verification of the exact conversion and noncommercial data use:
MVTEC_NONCOMMERCIAL_CONFIRMED=yes DINO_ONNX_LICENSE_VERIFIED=yes bash fetch.sh
python -m unittest -v
python evaluate.py --smoke
python evaluate.py
```

The downloader checks local copies too. Delete a mismatched file manually
before retrying. The SHA-256 values pin the bytes observed in this study.
Allow about 600 MiB of downloads and 2 GiB of disk. The smoke run writes
.local/smoke.json (one good and one defective toothbrush). The final run
writes [results.json](results.json). Timing and floating-point ties can vary.

## Protocol fixed before evaluation

- Bottle and grid represent an object and a texture. Each category is
  known at inference. Sort official train/good PNG paths, permute with a
  fresh NumPy default_rng(91), take 10 references then 20 calibration
  normals. Evaluate every official test PNG. Sorted paths within test and
  ordered train selections determine the split digest. Reject repeated
  decoded RGB inputs after resizing within each category. Physical instance
  IDs and pretraining overlap cannot be independently audited.
- Resize the whole RGB frame to 224² bicubically to preserve defect borders,
  overriding DINO's default center crop. Use each model's channel statistics.
  CLIP encodes the four 112² quadrants enlarged to 224² together per image.
  DINOv2-S/14 encodes one image at a time, dropping CLS for 16×16 tokens.
  No query shares an inference batch with another image.
- L2 normalize embeddings. For each location average the smallest three
  cosine distances against the same location in ten references. DINO
  **any** instead searches all 2,560 reference tokens, allowing several
  neighbors from one image. This changes both alignment and bank size.
  CLIP uses only the original tile branch. Backbone, quantization, context
  and spatial resolution differ, so cross-model gaps cannot isolate one factor.
- Image score = maximum local score. Flag scores strictly above the 19th
  smallest of 20 calibration maxima per category and method. This leaves
  at most one calibration false alarm, with no guarantee on future rates.
  No defective examples enter the bank or threshold. No test-driven selection.
- Pixel evaluation pools every test image including normals within category.
  Nearest-neighbor resize both score grids and binary masks to 224².
  Report AUROC and average precision (AP) separately at each level.
  These are coarse localization results at resized resolution. The official
  full-resolution benchmark and region-overlap metrics are outside scope.

## Sources and use

Noncommercial research only. Before using this dataset for a business purpose or commercial-facing demonstration, obtain separate permission from MVTec. Public visibility or this repository's MIT code license does not confer such a right. Paul Bergmann et al., *MVTec AD — A
Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*,
CVPR 2019. [MVTec Software GmbH](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
provides [category archives](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads)
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Resizing and cropping happen locally. No images, masks, embeddings or
weights are distributed. Repository code licensing does not relicense inputs.

- [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small) (Apache 2.0 upstream),
  [historical ONNX conversion](https://huggingface.co/onnx-community/dinov2-small), conversion-specific license not independently verified; do not fetch automatically.
- [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE) (MIT upstream),
  [Xenova ViT-B/32 quantized ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32).
  The CLIP revision remains pinned in [fetch.sh](fetch.sh); the historical DINO conversion revision is recorded above and its digest is preserved in `assets.sha256`. The CLIP file was reused from a hash-verified local cache; fresh download through this new script was not independently tested.
