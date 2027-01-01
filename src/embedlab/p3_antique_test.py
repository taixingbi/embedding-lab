"""Download and convert ANTIQUE's test labels. Refuses to run until all 24 training runs are validated. python -m embedlab.p3_antique_test"""
import json, sys
import urllib.request
from .data import *
from .p3 import OUT, P3

URL = "https://ciir.cs.umass.edu/downloads/Antique/antique-test.qrel"

if __name__ == "__main__":
    v = OUT / "validation_antique.json"; v = json.loads(v.read_text()) if v.exists() else {"runs": 0, "problems": []}
    if v["runs"] != len(P3["models"]) * len(P3["arms"]) * len(P3["seeds"]) or v["problems"]:
        sys.exit("locked: all runs must be finished and validated first (embedlab.p3_validate antique)")
    d = RAW / "antique"; f = d / "antique-test.qrel"
    if not f.exists():
        f.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    c, q = load_corpus("antique"), load_queries("antique"); rows = [(a, x, int(g)) for a, _, x, g in (l.split() for l in open(f))]
    for name, lo in (("test", 3), ("test_official", 2)):     # test: grades 3-4, as in train and dev; official: the readme's gain = grade - 1
        R = [(a, x, g - 1) for a, x, g in rows if g >= lo and x in c and a in q]
        (d / "qrels" / f"{name}.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{a}\t{x}\t{g}\n" for a, x, g in R)); print(name, len({r[0] for r in R}), "queries", len(R), "pairs")
