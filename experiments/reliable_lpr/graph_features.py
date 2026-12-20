import torch
from experiments.reliable_lpr.reference_policy import prerequisite_closure

def prerequisite_matrix(kcs,edges,device,depth=2):
    """Rows are target KCs; columns are their candidate prerequisites."""
    index={k:i for i,k in enumerate(kcs)}
    if len(index)!=len(kcs):raise ValueError("duplicate KC")
    matrix=torch.zeros((len(kcs),len(kcs)),device=device,dtype=torch.bool)
    for k,i in index.items():
        parents=prerequisite_closure({k},edges,depth)
        matrix[i,[index[p] for p in parents if p in index]]=True
    return matrix
