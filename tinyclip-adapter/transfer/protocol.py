import gzip
import json
from pathlib import Path
import numpy as np

GRID = [(0., 0.), (1., 0.)] + [(a, b) for a in (.25, .5, 1.) for b in (.01, .025, .05, .075)]


def scores(pred, seen):
    hit = np.asarray(pred).reshape(-1, 64) == np.arange(len(pred)//64)[:, None]
    acc = hit.mean(1)
    s, u = acc[:seen].mean(), acc[seen:].mean()
    return dict(overall=float(acc.mean()), seen=float(s), unseen=float(u),
                harmonic=float(2*s*u/(s+u)) if s+u else 0., per_class=acc.tolist())


def choose(rows):
    floor = rows[0]["unseen"] - .05
    return max((r for r in rows if r["unseen"] >= floor), key=lambda r: r["harmonic"])


def raw(part):
    def read(kind, offset):
        path = Path("assets", part + "-" + kind + ".gz")
        return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=offset)
    return read("images-idx3-ubyte", 16).reshape(-1, 28, 28), read("labels-idx1-ubyte", 8)


def plan():
    old = json.loads(Path("previous.json").read_text())
    vlm = json.loads(Path("vlm.json").read_text())
    assert len(set(vlm)) == 200 and len(set(old["t10k"])) == 640
    train, y = raw("train")
    test, t = raw("t10k")
    excluded = set(vlm) | set(old["t10k"])
    used = {test[i].tobytes() for i in excluded}
    used.update(x.tobytes() for x in train[old["train"]])
    rng = np.random.default_rng(5061)

    def draw(x, labels, classes, count):
        ids = []
        for c in range(classes):
            n = 0
            for i in rng.permutation(np.flatnonzero(labels == c)):
                key = x[i].tobytes()
                if key not in used:
                    used.add(key)
                    ids.append(int(i))
                    n += 1
                if n == count:
                    break
            assert n == count
        return ids

    split = dict(dev_train=draw(train, y, 4, 16), dev_eval=draw(train, y, 6, 64),
                 final_train=old["train"], test=draw(test, t, 10, 64))
    assert not excluded.intersection(split["test"])
    assert len(set(split["dev_train"] + split["dev_eval"] + split["final_train"])) == 544
    assert np.array_equal(y[split["final_train"]], np.repeat(np.arange(6), 16))
    return split


if __name__ == "__main__":
    from fetch import verify
    verify()
    split = plan()
    path = Path("split.json")
    if path.exists():
        assert json.loads(path.read_text()) == split
    else:
        path.write_text(json.dumps(split))
    assert scores(np.repeat(np.arange(6), 64), 4)["harmonic"] == 1
    assert choose([dict(unseen=.5, harmonic=.3), dict(unseen=.4, harmonic=.8)])["harmonic"] == .3
    print("Verified split and selection tests", {k: len(v) for k, v in split.items()})
