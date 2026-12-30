"""Does BGE's published training collection contain BEIR FiQA queries?  Usage: python -m embedlab.check_bge_overlap fiqa.parquet
File: huggingface.co/datasets/cfli/bge-full-data data/fiqa-00000-of-00001.parquet"""
import sys,json,pyarrow.parquet as pq
from embedlab.data import *
t=pq.read_table(sys.argv[1]).to_pylist(); print(len(t),{k:str(v)[:120] for k,v in t[0].items()})
Q=load_queries("fiqa"); C=load_corpus("fiqa")
b={norm(r["query"]) for r in t}
out={"rows":len(t)}
for s in ("train","dev","test"):
    qs={norm(Q[q]) for q in load_qrels("fiqa",s,True)}; out[s+"_queries_in_bge_collection"]=len(qs&b); out[s+"_queries"]=len(qs)
def docs(x): return {norm(d if isinstance(d,str) else d.get("text","")) for r in t for d in (r[x] or [])}
for s in ("train","dev","test"):
    rel={norm(C[d]) for r in load_qrels("fiqa",s,True).values() for d in r}
    out[s+"_relevant_docs"]=len(rel); out[s+"_rel_as_pos"]=len(rel&docs("pos")); out[s+"_rel_as_neg"]=len(rel&docs("neg"))
json.dump(out,open(RESULTS/"bge_collection_overlap.json","w"),indent=1); print(json.dumps(out,indent=1))
