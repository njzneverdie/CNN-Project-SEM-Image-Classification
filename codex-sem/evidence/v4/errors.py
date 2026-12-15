"""Descriptive follow-up on fixed ratio/p025 errors. Never used to fit the model."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image

from cases import metadata, read, require, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/'results'
DAY = '2016-02-03'
JULY = '2015-07-01'
# Zero-based SEM-01 manifest rows. Multipliers in thousands here only.
MAG_K = {1:100, 2:629.1, 6:40, 7:200, 15:300, 21:50, 39:20, 41:208.49, 46:30,
         57:10, 59:70, 72:15, 101:189.21, 113:250, 115:5, 120:267.59, 155:139.66,
         161:1, 254:202.79, 262:392.66, 277:49.38, 281:150}
FILM_FIELDS = {
    'magnification_x': ((364,716,530,745), {i:round(k*1000) for i,k in MAG_K.items()}),
    'wd_mm': ((184,715,350,746), {1:3.0,2:3.1}),
    'stage_t_deg': ((537,682,748,711), {1:0.0}),
    'stage_z_mm': ((538,712,748,744), {1:47.0}),
    'signal': ((360,682,531,712), {1:'InLens'}),
    'eht_kv': ((190,682,350,711), {1:5.0}),
}


def films(source, manifest, ids):
    images = {}
    for i in ids:
        path = source/manifest[i]['path']
        require(sha256(path.read_bytes()).hexdigest()==manifest[i]['sha256'],path)
        with Image.open(path) as im:
            require(im.size==(1024,768),path)
            images[i] = im.convert('L')
    result = {i:{} for i in ids}
    for k,(box,labels) in FILM_FIELDS.items():
        masks = {i:(np.asarray(im.crop(box))<170).tobytes() for i,im in images.items()}
        lookup = {masks[i]:v for i,v in labels.items()}
        require(len(lookup)==len(labels) and set(masks.values())==set(lookup),k)
        for i in ids:
            result[i][k] = lookup[masks[i]]
    return result, images


def sums(z,h,w):
    z = np.pad(z,((1,0),(1,0))).cumsum(axis=0).cumsum(axis=1)
    return z[h:,w:]-z[h:,:-w]-z[:-h,w:]+z[:-h,:-w]


def overlap(i,j,images,fields):
    # Search translations at a fixed scale inferred from printed magnification.
    def key(k):
        return fields[k]['magnification_x'],k
    a,b = sorted([i,j],key=key)
    scale = key(a)[0]/key(b)[0]
    if scale < .25:
        return ''
    small = images[a].crop((0,0,1024,672)).resize((256,168),Image.Resampling.LANCZOS)
    template = images[b].crop((128,144,896,624)).resize(
        (round(192*scale),round(120*scale)),Image.Resampling.LANCZOS)
    im,t = np.asarray(small,dtype=float),np.asarray(template,dtype=float)
    t -= t.mean()
    h,w = t.shape
    top = np.fft.irfft2(np.fft.rfft2(im)*np.fft.rfft2(t,s=im.shape).conj())
    top = top[:im.shape[0]-h+1,:im.shape[1]-w+1]
    var = sums(im**2,h,w)-sums(im,h,w)**2/t.size
    require(np.all(var>0) and t.std()>0,'Flat field')
    cor = top/np.sqrt(var*(t*t).sum())
    y,x = np.unravel_index(cor.argmax(),cor.shape)
    direct = np.corrcoef(im[y:y+h,x:x+w].ravel(),t.ravel())[0,1]
    require(abs(cor[y,x]-direct)<1e-9,'Registration')
    return round(float(direct),7)


def build(source, cache):
    lock = json.loads((OUT/'design.json').read_text())
    def prev(path):
        return read(ROOT/path,lock['inputs'][path])
    def current(file):
        return read(OUT/file,lock['outputs'][file])
    manifest = prev('results/manifest.csv')
    ids = {m['path']:i for i,m in enumerate(manifest)}
    split = prev('v2/results/splits.csv')
    dates = {ids[r['path']]:r['date'] for r in split if r['scheme']=='date'}
    group = {ids[r['path']]:r['group'] for r in split if r['scheme']=='image'}
    freq = Counter(group.values())
    feb = sorted(i for i in dates if dates[i]==DAY)
    july = sorted(i for i in dates if dates[i]==JULY)
    require((len(feb),len(july))==(56,50),'Days')
    fields,images = films(source,manifest,feb)
    fields.update(metadata(source,manifest,july))
    x = load(cache,'texture',lock)
    calls = {(int(r['offset']),int(r['id'])):r for r in current('decisions.csv') if r['method']=='ratio'}
    flagged = [i for i in feb if int(calls[0,i]['p025'])]
    require(flagged==[7,113,169,281],'Historical alarms')
    prior = Counter()
    for r in prev('v3/results/july.csv'):
        prior[ids[r['path']]] += int(r['flag'])
    bank = defaultdict(list)
    for r in current('banks.csv'):
        if r['offset']=='0':
            bank[int(r['film']),int(r['cal']),r['label']].append(int(r['id']))
    cal_scores,test = defaultdict(list),{}
    for r in current('scores.csv'):
        if r['offset']=='0':
            f,c = int(r['film']),int(r['cal'])
            if r['role']=='test':
                test[f,c,int(r['id'])] = r
            else:
                cal_scores[f,c].append(float(r['ratio']))
    for i in feb+july:
        call = calls[0,i]
        f = int(call['film'])
        base = dict(row=i,path=manifest[i]['path'],date=dates[i],label=manifest[i]['label'],
                    group_n=freq[group[i]], flags_v3_july=prior.get(i,''),
                    pooled=call['pooled'], p025=call['p025'],
                    p025_offsets='|'.join(calls[o,i]['p025'] for o in range(4)),
                    tilt_deg='',stage_t_deg='',stage_z_mm='')
        base.update(fields[i])
        for j in flagged:
            base['aligned_r_'+str(j)] = overlap(i,j,images,fields) if i in images and i!=j else ''
        total = hits = 0
        rotations = []
        for c in range(4):
            if c==f:
                continue
            r = dict(base,cal=c)
            for lab in ('films','porous'):
                candidates = bank[f,c,lab]
                require(i not in candidates and all(dates[j]!=dates[i] for j in candidates),'Day overlap')
                distances = np.linalg.norm(x[candidates]-x[i],axis=1)
                order = np.argsort(distances,kind='stable')[:5]
                near = [candidates[k] for k in order]
                r[lab+'_d5'] = distances[order[-1]]
                r[lab+'_rows'] = '|'.join(map(str,near))
                r[lab+'_days'] = '|'.join(dates[k] for k in near)
            r['ratio'] = r['films_d5']/r['porous_d5']
            for col,old in [('films_d5','texture5'),('ratio','ratio')]:
                require(abs(r[col]-float(test[f,c,i][old]))<1e-10,(i,c,col))
            r['exceed'] = sum(s>=r['ratio'] for s in cal_scores[f,c])
            total += len(cal_scores[f,c])
            hits += r['exceed']
            rotations.append(r)
        rank = Fraction(1+hits,1+total)
        require(rank==Fraction(call['pooled']) and int(call['p025'])==int(rank<=Fraction(1,40)),i)
        yield from rotations


def describe(rows):
    first = {r['row']:r for r in rows}
    for name in ('films','porous'):
        for val in ('1','0'):
            selection = [i for i,r in first.items() if r['label']==name and r['p025']==val]
            print(name,val,len(selection),Counter(first[i]['wd_mm'] for i in selection))
            print('magnifications',Counter(first[i]['magnification_x'] for i in selection))
            for k in ('films_d5','porous_d5','ratio','magnification_x'):
                print(k,median(median(r[k] for r in rows if r['row']==i) for i in selection))
    for i in (7,113,169,281,389,433,395):
        block = [r for r in rows if r['row']==i]
        print(i, first[i]['p025_offsets'],first[i]['pooled'],first[i]['group_n'],
              [r['exceed'] for r in block])
        for r in block:
            print(r['cal'], round(r['films_d5'],5),round(r['porous_d5'],5),
                  round(r['ratio'],5),r['films_days'].split('|')[0],r['porous_days'])
        if i<300:
            key = 'aligned_r_'+str(i)
            values = sorted([(r[key],j) for j,r in first.items() if r[key]!=''], reverse=True)
            print('registered',len(values),values[:8])


if __name__=='__main__':
    if len(sys.argv)!=4:
        sys.exit('Usage: errors.py IMAGE_ROOT V4_NPZ NEW_CSV')
    rows = list(build(Path(sys.argv[1]),Path(sys.argv[2])))
    require(len(rows)==318,'Expected three rotations per image')
    describe(rows)
    with Path(sys.argv[3]).open('x',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
