"""Run numerical checks without using a held-out SEM feature or outcome."""
import compare as c
import tail
import numpy as np
from math import isclose


def require(test, note):
    if not test:
        raise AssertionError(note)


def pooling():
    rng = np.random.default_rng(306)
    ids = np.arange(1,28,2)
    history = ids[:12]
    tiles = c.unit(rng.normal(size=(len(ids),16,6208)))
    bank = c.tile_bank(ids, tiles, history)
    # Compare two query parents and all reference parents with direct subtraction.
    for z in (12,13):
        for j in range(12):
            for k in (0,7,15):
                d = np.linalg.norm(tiles[z,k]-tiles[j],axis=1)
                np.testing.assert_allclose(bank[ids[z],k,ids[j]], min(d),rtol=0,atol=1e-12)
    require(np.isnan(bank[:,:,ids[-1]]).all(),"Test image in bank")
    meta = {i:{"date":str(i),"group":str(i)} for i in ids}
    x = {"texture":c.unit(rng.normal(size=(472,32)))}
    # Six parent distances. Reproducing the closest parent 16 times must not
    # let it take all five places. Four of sixteen query tiles have a 2:1 ratio.
    bank[ids[-1],:,ids[:6]] = np.arange(1,7)[:,None]
    bank[ids[-1],:,ids[6:12]] = np.arange(1,7)[:,None]
    bank[ids[-1],:4,ids[:6]] *= 2
    methods = ("texture","tile_quartile","tile_max","tile_mean","centered","day_axis")
    def predict():
        return c.score(meta,x,bank,ids[:6],ids[6:12],ids[-1:],methods)
    q = predict()
    np.testing.assert_allclose([q["tile_quartile"][0],q["tile_max"][0],q["tile_mean"][0]],
                               np.log(2)*np.array([1,1,.25]),rtol=0,atol=1e-12)
    bank[ids[-1],3,ids[:6]] /= 2
    require(predict()["tile_quartile"][0]==0,"Three tiles passed four-tile rule")
    for key in ("group","date"):
        meta[ids[-1]][key] = meta[ids[0]][key]
        try:
            predict()
        except ValueError:
            pass
        else:
            raise AssertionError("Overlap not rejected")
        meta[ids[-1]][key] = str(ids[-1])


def metrics():
    pos = {0,1}
    for scores,expected in (([4,3,2,1],(1,1,2)),([1,2,3,4],(0,0,0)),([2]*4,(.5,.025,0))):
        result = c.roc(dict(enumerate(scores)),pos)
        np.testing.assert_allclose(result[1:],expected,rtol=0,atol=1e-13)
    # With 20 negatives, one error is exactly 5% and must be rejected.
    scores = dict.fromkeys(range(22),0.)
    scores.update({0:3.,1:2.,2:2.})
    _,_,partial,best = c.roc(scores,pos)
    require(best==1 and isclose(partial,.75),"Strict 5% boundary or interpolation")
    # Distinct day centers must receive equal weight despite unequal image counts.
    meta = {i:{"date":str(i==0)} for i in range(4)}
    a = np.array([[1.,0.],[0.,1.],[0.,1.],[0.,1.]])
    np.testing.assert_allclose(c.day_center(a,np.arange(4),meta),[.5,.5])


if __name__ == "__main__":
    pooling()
    metrics()
    tail.self_test()
    print("Passed distance, distinct parent, four-tile, date/field, ties, strict budget and training controls.")
