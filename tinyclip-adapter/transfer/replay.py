"""Offline replay. No network, images, model or GPU required."""
import json
from pathlib import Path
import numpy as np
from protocol import GRID, choose, scores

def read(name):
    return json.loads(Path(name + ".json").read_text())


def replay():
    ids = read("split")
    assert len(set(ids["test"])) == 640
    assert not set(ids["test"]).intersection(read("vlm") + read("previous")["t10k"])
    assert len(set(ids["dev_train"] + ids["dev_eval"] + ids["final_train"])) == 544
    dev = read("dev")
    final = read("final")
    assert [tuple(r["params"]) for r in dev["rows"]] == GRID
    assert choose(dev["rows"])["params"] == dev["selected"]
    assert [tuple(r["params"]) for r in final["rows"]] == GRID[:2] + [tuple(dev["selected"])]
    for n, report in [(4, dev), (6, final)]:
        print(n, report["fit_seconds"], report["seconds"], report.get("peak_bytes"))
        for row in report["rows"]:
            pred = row["predictions"]
            assert len(pred) == (384 if n == 4 else 640)
            assert all(0 <= i < (6 if n == 4 else 10) for i in pred)
            for k, v in scores(pred, n).items():
                np.testing.assert_allclose(row[k], v, atol=1e-12)
            if n == 6 or row["params"] in [[0., 0.], [1., 0.], dev["selected"]]:
                print(row["params"], row["head_ms"], scores(pred, n))

    pred = np.asarray([r["predictions"] for r in final["rows"]]).reshape(3, 10, 64)
    hits = pred == np.arange(10)[None, :, None]
    rng = np.random.default_rng(5061)
    classes = []
    for c in range(10):
        indices = rng.integers(64, size=(5000, 64))
        classes.append(hits[:, c, :][:, indices].mean(-1))
    acc = np.stack(classes, axis=1)
    s, u = acc[:, :6].mean(1), acc[:, 6:].mean(1)
    h = 2*s*u / np.maximum(s+u, 1e-12)
    for i, label in enumerate(["frozen", "original"]):
        for key, metric in zip(["overall", "seen", "unseen", "harmonic"], [acc.mean(1), s, u, h]):
            ci = np.quantile(100*(metric[2] - metric[i]), [.025, .975])
            print("selected minus", label, key, ci.round(3))


if __name__ == "__main__":
    replay()
