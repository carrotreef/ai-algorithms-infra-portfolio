"""Offline information retrieval benchmark; all documents/queries are synthetic."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Small authored corpus for demonstrations, not a production or external benchmark.
DOCS = [
("d01", "The night train leaves Cedar Station at 21:20 on weekdays. Bikes require a reservation."),
("d02", "Cedar Station ticket office opens at 07:00 on weekends. Refund requests must be submitted online."),
("d03", "The library lends laptops for seven days. Renewals are accepted twice."),
("d04", "The library opens until 20:00 on Thursdays. Laptop charging stations are on the second floor."),
("d05", "An orchard irrigation cycle starts at dawn. Soil sensors record moisture every ten minutes."),
("d06", "For balcony herbs, irrigate after the soil dries. Basil prefers several hours of direct sunlight."),
("d07", "A Python cache stores computed values keyed by inputs. Invalidation removes outdated entries."),
("d08", "Image caches store thumbnails on disk. Clearing the cache does not delete source images."),
("d09", "A sourdough starter rests overnight. Feed the starter with equal weights of flour and water."),
("d10", "Yeast bread uses warm water to activate yeast. Proof the dough until doubled in volume."),
("d11", "The astronomy club meets on Friday evenings at the observatory. Bring a red flashlight."),
("d12", "The photography club meets on Monday afternoons. Bring a camera with a charged battery."),
("d13", "A validation split must exclude groups present in training. Fit preprocessing only on training rows."),
("d14", "The deployment pipeline verifies input schema and stores a model checksum. It rolls back failed releases."),
("d15", "The river museum has free admission on the first Sunday each month. Guided tours require tickets."),
("d16", "Admission to the botanical garden is free for children. Guided tours begin at noon."),
]
QUERIES = [
("When does the weekday night train depart?", ["d01"]),
("How can I request a refund for a Cedar train ticket?", ["d02"]),
("For how long may I borrow a laptop?", ["d03"]),
("Where can I charge my laptop in the library?", ["d04"]),
("How often does the orchard moisture sensor collect data?", ["d05"]),
("How much light does basil need?", ["d06"]),
("How do I remove stale cached function results?", ["d07"]),
("Does deleting thumbnail cache erase original photos?", ["d08"]),
("What proportions of ingredients feed a bread starter?", ["d09"]),
("How do I know when dough has finished proofing?", ["d10"]),
("What flashlight should I take to the astronomy meeting?", ["d11"]),
("Which day is photography club?", ["d12"]),
("How do I avoid group leakage in validation?", ["d13"]),
("What happens if a deployment fails?", ["d14"]),
("When can I visit the river museum without paying?", ["d15"]),
("Who can enter the botanical garden free?", ["d16"]),
("What clubs meet regularly?", ["d11","d12"]),
("How can I get a guided tour?", ["d15","d16"]),
]

def scores(query, docs, analyzer):
    vec = TfidfVectorizer(analyzer=analyzer,
                          ngram_range=(1,2) if analyzer=="word" else (3,5),
                          sublinear_tf=True)
    matrix = vec.fit_transform(docs)
    # TF-IDF has unit L2 normalization; dot product gives cosine similarity.
    return (matrix @ vec.transform([query]).T).toarray().ravel()

def search(query, method, k=5):
    names, docs = zip(*DOCS)
    if method == "hybrid":
        w, c = scores(query, docs, "word"), scores(query, docs, "char_wb")
        # Reciprocal rank fusion, fixed weights; no tuned test-set parameters.
        def ranks(s):
            rank = np.empty(len(s), dtype=int)
            rank[np.argsort(-s, kind="stable")] = np.arange(1,len(s)+1)
            return rank
        s = 1 / (60 + ranks(w)) + 1 / (60 + ranks(c))
    else:
        s = scores(query, docs, method)
    order = np.argsort(-s, kind="stable")[:k]
    return [{"id":names[i], "text":docs[i], "score":float(s[i])} for i in order]

def evaluate(method):
    recalls, rrs, ndcgs = [], [], []
    for q, targets in QUERIES:
        ids = [r["id"] for r in search(q, method, 5)]
        hit = np.asarray([i in targets for i in ids], dtype=float)
        recalls.append(hit.sum()/len(targets))
        nz = np.flatnonzero(hit)
        rrs.append(1/(nz[0]+1) if len(nz) else 0.)
        disc = 1/np.log2(np.arange(2,len(hit)+2))
        ndcgs.append(float(hit @ disc / disc[:min(5,len(targets))].sum()))
    return {k:round(float(np.mean(v)),6) for k,v in
            [("recall@5",recalls),("mrr@5",rrs),("ndcg@5",ndcgs)]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query")
    p.add_argument("--method", choices=["word","char_wb","hybrid"], default="hybrid")
    p.add_argument("--output", type=Path)
    args=p.parse_args()
    if args.query is not None:
        result={"query":args.query, "retrieved_evidence":search(args.query,args.method,3)}
    else:
        result={"dataset":"authored synthetic corpus", "documents":len(DOCS), "queries":len(QUERIES),
                "metrics":{m:evaluate(m) for m in ["word","char_wb","hybrid"]}}
    text=json.dumps(result,ensure_ascii=False,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n", encoding="utf-8")

if __name__=="__main__":
    main()
