"""Audit saved predictions without running inference."""
import json
from pathlib import Path
import numpy as np

r = json.loads(Path("results.json").read_text())
split = json.loads(Path("split.json").read_text())
assert len(set(split["train"])) == 96 and len(set(split["t10k"])) == 640
truth = np.arange(640) // 64
correct = []
for key in ("frozen", "adapted"):
    row = r[key]
    pred = np.array(row["predictions"])
    cm = np.bincount(10 * truth + pred, minlength=100).reshape(10, 10)
    assert cm.tolist() == row["confusion"]
    hits = (pred == truth).astype(int)
    assert hits.mean() == row["accuracy"]
    assert hits[:384].mean() == row["seen"]
    assert hits[384:].mean() == row["unseen"]
    correct.append(hits)

rng = np.random.default_rng(5060)
for label, section in [("all", slice(None)), ("seen", slice(0, 6)), ("unseen", slice(6, 10))]:
    delta = (correct[1] - correct[0]).reshape(10, 64)[section]
    samples = np.stack([rng.choice(group, (5000, 64)).mean(1) for group in delta])
    print(label, "gained", (delta == 1).sum(), "lost", (delta == -1).sum(),
          "95% paired interval (pp)", np.round(np.quantile(samples.mean(0), [.025, .975])*100, 2))
