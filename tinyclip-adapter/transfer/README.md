# Can a development split rescue TinyCLIP transfer?

The earlier adapter collapsed on four unseen apparel classes. Scaling its
residual and subtracting a common seen-class bias recovers unseen accuracy
but overcorrects. Three seen classes now have zero correct predictions.
Use the original adapter if overall accuracy on this balanced mixture is
the goal. The selected variant wins on the prespecified harmonic mean H.

## Single fresh test pass

All predictions compete against all ten text labels. S and U are accuracies
on classes 0-5 and 6-9 respectively. H = 2SU/(S+U), zero if both are zero.

| Method | Overall % | S % | U % | H % | Head ms |
|---|---:|---:|---:|---:|---:|
| Frozen | 18.91 | 14.06 | 26.17 | 18.29 | 0.311 |
| Original | 47.81 | 78.91 | 1.17 | 2.31 | 0.482 |
| Selected | 31.41 | 15.36 | 55.47 | 24.06 | 0.438 |

Correct counts out of 64, in ID order:

| Method | Tee | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Boot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 31 | 2 | 1 | 18 | 0 | 2 | 0 | 12 | 48 | 7 |
| Original | 44 | 61 | 48 | 43 | 43 | 64 | 1 | 1 | 0 | 1 |
| Selected | 0 | 0 | 22 | 19 | 18 | 0 | 33 | 62 | 33 | 14 |

95% percentile intervals for selected minus comparator, in percentage points.
Resample 64 images within each class with replacement 5,000 times using
shared indices for all methods, seed 5061. Recompute H inside each replicate.
These intervals condition on the trained model, chosen grid point and classes.

| Comparator | Overall | S | U | H |
|---|---|---|---|---|
| Frozen | [9.06,16.09] | [-3.13,5.73] | [23.44,35.16] | [1.01,10.58] |
| Original | [-19.53,-13.28] | [-67.71,-59.38] | [49.22,59.38] | [16.85,26.50] |

## Selection before final inference

- Use official train only for development. Train on 16 images each of IDs
  0-3. Validate with six candidates on 64 different images per class for
  IDs 0-5. Coat and sandal act as pseudo-unseen. The final head uses the
  previous 96 train IDs (16 per class, 0-5), disjoint from both dev sets.
- Both stages freeze TinyCLIP. Fit a 512-32-512 GELU residual adapter A
  with zero-initialized output for 40 full-batch AdamW steps at lr .003,
  decay .01, seed 5060. Train using normalized image and text features,
  six or four training labels, cosine scale 50, cross entropy. Keep prompts
  and preprocessing from the original experiment.
- At inference score each text vector by cosine with x + alpha A(x).
  Subtract b for every seen candidate. Frozen and original use (0,0) and
  (1,0). Also evaluate alpha in {.25,.5,1} crossed with b in
  {.01,.025,.05,.075} on dev. Maximize H with U at least frozen U minus
  five percentage points. First grid entry wins ties. Frozen dev U was
  only 3.13%, so the floor was ineffective. Selected (.5,.075) reached
  dev S 49.22%, U 67.19%, H 56.82%. Bias hit the grid boundary.
- dev.json SHA-256 before final execution:
  02A2405ADA879411F7606F899308AAE022D992D3ABF8CFF1DBE6BF52E3353F44
  The development task has fewer labels and different pseudo-unseen
  classes. The large H drop on transfer cautions against deploying this
  threshold. No retuning after the test.
- split.json stores zero-based IDs grouped by class. New test images
  exclude both the original 640 IDs (previous.json) and the 200 IDs from
  vlm-alignment/results/fashion.json (vlm.json), plus exact pixel duplicates.
  This checks fresh images with the same class semantics. Prior results
  motivated the hypothesis. Pretraining overlap is unknown.

## Reproduce

Run in a writable copy. Python 3.12.10 on Windows, dependency versions in
final.json. Offline replay needs only NumPy. Each stage replaces its own
output JSON. Keep original records separately. Use --cpu on both study
commands if GPU activity is uncertain.

```sh
python replay.py
python fetch.py
python protocol.py
python study.py dev
python study.py final
```

[MIT TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)
and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
via TensorFlow Keras. Exact URLs and SHA-256 in assets.json. This run
reused verified local public files. No model or image data bundled.

Single desktop RTX 5060. Inspect clients before launch. The guard checks
twice before each stage and periodically during encoding. C+G activity can
escape detection. Allocator limited to 22%. Dev/final fit took 0.223/0.189 s
including optimizer setup. Stage times 5.889/9.168 s include model transfer,
encoding, safety pauses and scoring. Peak PyTorch allocations were
204765696/205356032 bytes across each stage. Head times are single wall-clock
observations over all 640 cached embeddings including CPU prediction copy.
No warmup or repeated timing. Small differences are inconclusive.
