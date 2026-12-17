"""Linear pairwise ranking on the source bank, in the span of its unit vectors."""
from collections import Counter
import math
import numpy as np

METHODS = ("all_films", "upper_tail")


def day_weights(meta,ids):
    dates = [meta[i]["date"] for i in ids]
    n = Counter(dates)
    return np.array([1./(len(n)*n[d]) for d in dates])


def weights(scores, tail):
    n = len(scores)
    if not tail:
        return np.full(n,1/n)
    mass = n/20.
    edge = np.sort(scores)[-math.ceil(mass)]
    selected, tied = scores>edge, scores==edge
    return (selected+(mass-selected.sum())/tied.sum()*tied)/mass


def step(scores, nf, wp, tail):
    wf = weights(scores[:nf],tail)
    diff = scores[:nf,None]-scores[None,nf:]
    pairs = wf[:,None]*wp[None,:]
    gradient = pairs/(1+np.exp(-diff))
    return np.r_[gradient.sum(axis=1),-gradient.sum(axis=0)],pairs,diff,wf


def train(x, nf, wp, tail):
    gram = x@x.T
    alpha = np.zeros(len(x))
    avg = np.zeros(len(x))
    for n in range(1,513):
        g,_,_,_ = step(gram@alpha,nf,wp,tail)
        alpha -= (g+.01*alpha)/math.sqrt(n)
        if n>256:
            avg += alpha/256
    def loss(a):
        _,pairs,diff,_ = step(gram@a,nf,wp,tail)
        return float(np.sum(pairs*np.logaddexp(0,diff))+.005*(a@(gram@a)))
    w = x.T@avg
    norm = np.linalg.norm(w)
    if not np.isfinite(norm) or norm<=1e-12:
        raise ValueError("Degenerate source direction")
    s = gram@avg
    wf = weights(s[:nf],tail)
    metrics = dict(initial=math.log(2),final=loss(alpha),averaged=loss(avg),norm=norm)
    return w/norm,metrics,wf,s[:nf]


def fit(meta, native, films, porous, queries, key, records):
    ix = np.r_[films,porous]
    for field in ("date","group"):
        if {meta[i][field] for i in ix} & {meta[i][field] for i in queries}:
            raise ValueError("Held-out day/field in fitting bank")
    if len(set(ix))!=len(ix) or any(meta[i]["date"]>="2015" for i in ix):
        raise ValueError("Invalid bank")
    wf,wp = (day_weights(meta,ids) for ids in (films,porous))
    x = native[ix]
    origin = (np.r_[wf,wp]/2)@x
    out = {}
    for method in METHODS:
        direction,loss,weight,score = train(x,len(films),wp,method=="upper_tail")
        out[method] = (native[queries]-origin)@direction
        records["fits"].append(dict(**key,method=method,n_films=len(films),n_porous=len(porous),
                                    **loss,active=int((weight>0).sum())))
        for i,a,s in zip(films,weight,score,strict=True):
            records["weights"].append(dict(**key,method=method,id=i,date=meta[i]["date"],score=s,weight=a))
    return out


def self_test():
    np.testing.assert_allclose(weights(np.zeros(65),True),np.full(65,1/65))
    np.testing.assert_allclose(weights(np.arange(65),True)[-4:],np.array([.25,1,1,1])/3.25)
    np.testing.assert_allclose(weights(np.r_[np.zeros(56),np.ones(4)],True)[56:],np.ones(4)/4)
    x = np.array([[1.,0.],[0.,1.],[0.,-1.],[-1.,0.]])
    for tail in (False,True):
        v,info,_,_ = train(x,2,np.array([.5,.5]),tail)
        np.testing.assert_allclose(v,[-2**-.5,-2**-.5],atol=1e-10)
        if info["averaged"]>=info["initial"]:
            raise ValueError("Simple training case")
