# TinyCLIP few-shot adaptation loses unseen classes

Can a small image adapter learn grayscale apparel while retaining zero-shot
transfer? On this fixed Fashion-MNIST subset the answer depends on the
candidate labels. The adapter gained 249 and lost 18 correct predictions on
seen classes. On unseen classes it gained one and lost 62.

| Test subset | Candidates | Frozen | Adapter | Change in pp (95% paired interval) |
|---|---:|---:|---:|---:|
| All 640 | 10 | 19.38% | 45.94% | +26.56 [23.12, 30.00] |
| Seen 384 | 10 | 15.63% | 75.78% | +60.16 [55.47, 64.84] |
| Unseen 256 | 10 | 25.00% | 1.17% | -23.83 [-28.12, -19.53] |
| Unseen 256 | 4 | 42.19% | 51.95% | +9.77 (diagnostic) |

All 64 sneakers became sandals. Only 3 of 256 unseen images were classified
correctly against ten labels, versus 133 when an oracle restricted candidates
to the four unseen labels. This gap suggests strong bias toward training
labels. A system without that oracle should use the ten-way result.

## Protocol

- Seed 5060. Draw 16 official train images per class for IDs 0 through 5.
  Draw 64 official test images for each ID 0 through 9. Skip exact pixel
  duplicates across the entire selection. split.json contains ordered
  zero-based indices within each official partition. IDs 6 through 9 are
  shirt, sneaker, bag and ankle boot. Unseen refers to adapter supervision.
  The pretraining corpus was not checked for overlap. Previous Fashion-MNIST subsets in this repository may overlap this test subset; this is a different model and protocol, so do not compare their headline metrics directly.
- Freeze TinyCLIP in eval mode. Bicubic resize to 224, clamp, broadcast
  grayscale to RGB and normalize with the published mean and std. Use
  tokenizer.json and the exact single prompts in results.json, including
  the original awkward article for ankle boot. No prompt sweep.
- Cache normalized image features. Train a 512-32-512 bias-free GELU
  residual branch (32,768 parameters, zero final layer) on GPU. Normalize
  the sum. Full-batch cross entropy over six frozen text vectors, cosine
  scale 50, AdamW lr 0.003 and weight decay 0.01 for 40 updates. Training
  loss fell from 1.5982 to 0.0480 before the final update.
- Fixed last step, no model selection. One held-out pass shared by both
  methods. Top-1 by cosine similarity. Confusion rows are true labels.
  audit.py resamples paired image outcomes within each class 5,000 times
  and takes percentile bounds. These describe image sampling conditional
  on this model and class set. Single seed, small sample, no uncertainty
  over training or future categories. Four-way predictions were not saved
  individually so only ten-way metrics can be audited offline.

## Reproduction

Use a writable copy on an idle single NVIDIA GPU with nvidia-smi and
Windows PowerShell. Tested on Windows with Python 3.12.10 and CUDA PyTorch
2.16.0+cu132. Exact package versions and driver are in results.json.
Run audit before reproducing because gpu replaces results.json.

```sh
python audit.py
python fetch.py
python experiment.py cpu
python experiment.py gpu
```

The CPU smoke checks real train features, optimization and synthetic perfect
scores. The GPU guard samples twice two seconds apart, checks free memory
and process types and pauses between groups of four evaluation batches.
Inspect desktop activity first because C+G processes may compute between
samples. PyTorch allocator capped at 22%. RTX 5060 peak allocated 205,356,032
bytes, excluding driver and cache. Synchronized adapter fit took 0.330 s
including setup. Pipeline took 9.693 s from model transfer through scoring,
including safety pauses, excluding downloads, CPU loading and initial guard.
These wall times describe this run only.

## Sources

- [TinyCLIP 8M/3M](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)
  (MIT). Pinned commit and upstream safetensors SHA-256 in fetch.py.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
  by Xiao, Rasul and Vollgraf (MIT), via the TensorFlow Keras public bucket.
  assets.json records exact URLs and SHA-256 of downloaded bytes. Keep this
  manifest to verify reproduction. No weights or images are bundled.

## Follow-up: calibrated transfer on fresh images

[Transfer calibration experiment](transfer/README.md) selects residual scaling and seen-class correction using pseudo-unseen development categories, then evaluates a fresh set excluding previous test IDs. Harmonic mean improves but three seen classes fail completely. No retrospective tuning of the original test results.
