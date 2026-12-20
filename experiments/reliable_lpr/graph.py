"""Load candidate prerequisite edges, never taxonomy edges."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict, deque

def load_graph(path, catalog_kcs):
    raw=Path(path).read_bytes()
    graph=json.loads(raw.decode("utf-8-sig"))
    if graph.get("schema")!="kc-cleaned-prerequisite-candidates-v1" or graph.get("status")!="candidate_unverified" or graph.get("complete") is not True:
        raise ValueError("expected complete cleaned prerequisite candidate graph")
    def kc(x):
        if not isinstance(x,str) or not x.startswith("KC:") or not x[3:]:
            raise ValueError("invalid KC identifier")
        return x[3:]
    nodes={kc(x) for x in graph["node_ids"]}
    edges=set()
    outgoing=defaultdict(list)
    indegree=dict.fromkeys(nodes,0)
    for e in graph["edges"]:
        if e["relation"]!="PREREQUISITE_OF":
            raise ValueError("non-prerequisite edge")
        a,b=kc(e["source_id"]),kc(e["target_id"])
        if a not in nodes or b not in nodes or a==b or (a,b) in edges:
            raise ValueError("invalid prerequisite edge")
        edges.add((a,b))
        outgoing[a].append(b)
        indegree[b]+=1
    queue=deque(k for k,n in indegree.items() if n==0)
    visited=0
    while queue:
        a=queue.popleft()
        visited+=1
        for b in outgoing[a]:
            indegree[b]-=1
            if indegree[b]==0:queue.append(b)
    if visited!=len(nodes):raise ValueError("prerequisite cycle")
    known=set(map(str,catalog_kcs))
    return tuple(sorted(edges)), {"sha256":hashlib.sha256(raw).hexdigest(),
        "nodes":len(nodes),"edges":len(edges),"catalog_overlap":len(nodes&known),
        "unmatched_catalog_kcs":sorted(known-nodes),
        "status":"candidate_unverified"}
