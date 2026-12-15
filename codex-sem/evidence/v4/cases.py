"""Audit the fixed SEM-03 July subset. No SEM-04 scores or decision rules are read."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / 'v2/results'
V3 = ROOT / 'v3/results'
# The numbers are zero-based row positions in the SEM-01 manifest, excluding the header.
# Every distinct mask was visually transcribed from the NFFA instrument footer.
FIELDS = {
    'magnification_x': ((364,716,530,745), {303:250, 440:200, 389:2500, 360:500, 367:25000, 321:1000}),
    'wd_mm': ((184,715,350,746), {303:3.1, 395:3.6, 440:3.7}),
    'tilt_deg': ((734,716,905,745), {303:45.0}),
    'signal': ((360,682,540,712), {303:'SE2'}),
    'eht_kv': ((190,682,350,711), {303:2.00}),
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, path)
    return list(csv.DictReader(data.decode().splitlines()))


def load(path, key, lock):
    with np.load(path, allow_pickle=False) as cache:
        x = cache[key]
    require(sha256(x.tobytes()).hexdigest() == lock['features'][key], key)
    return x.astype(np.float64)


def metadata(source, manifest, ids):
    masks = {}
    for i in ids:
        row = manifest[i]
        file = source / row['path']
        require(sha256(file.read_bytes()).hexdigest() == row['sha256'], file)
        with Image.open(file) as img:
            gray = img.convert('L')
            masks[i] = {k:(np.asarray(gray.crop(box)) < 170).tobytes()
                        for k,(box,_) in FIELDS.items()}
    output = {i:{} for i in ids}
    for key,(_,labels) in FIELDS.items():
        templates = {masks[i][key]:v for i,v in labels.items()}
        require(len(templates)==len(labels), key)
        for i in ids:
            require(masks[i][key] in templates, (i,key))
            output[i][key] = templates[masks[i][key]]
    return output


def historical(july, films):
    # Count every film ahead of or tied with a given July image in each old ROC.
    calls = read(V3/'decisions.csv','a9dffc9ac3c88813cf6ffe7f302cc4b6208733d5487c92151b7e7cfe3e14fe99')
    detail = read(V3/'components.csv','e01bc994ffc4f9cd41303b0612c38ac9cbeb39e33cbb8cee76a273272c90ca8a')
    prior = read(V3/'july.csv','755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c')
    require(len(prior)==1000 and Counter(tuple(r.values()) for r in prior)==
            Counter(tuple(r.values()) for r in calls if r['path'] in july),'July records')
    flagged, rank, score = Counter(), {}, defaultdict(dict)
    for r in calls:
        if r['fold']!='3':
            continue
        k, p = (r['method'],r['rule']), r['path']
        if k[1]!='single':
            score[k][p] = -float(r['rank'])
        if p in july:
            flagged[p] += int(r['flag'])
            rank[k,p] = float(r['rank'])
    for r in detail:
        if (r['fold'],r['cal_fold'],r['role'])==('3','0','test'):
            score[r['method'],'single'][r['path']] = float(r['score'])
    require(len(score)==20 and len(rank)==1000 and all(set(s)==july|films for s in score.values()),'ROC sets')
    costs = {p:{'fp_'+m+'_'+k:sum(s[f]>=s[p] for f in films)
                for (m,k),s in sorted(score.items())} for p in july}
    return flagged, rank, costs, score['raw','single']


def build(source, old, new):
    l2 = json.loads((V2/'design.json').read_text())
    l3 = json.loads((V3/'design.json').read_text())
    manifest = read(ROOT/'results/manifest.csv', l2['sha256']['manifest.csv'])
    idx = {r['path']:i for i,r in enumerate(manifest)}
    split = read(V2/'splits.csv', l2['sha256']['splits.csv'])
    dates = {r['path']:r for r in split if r['scheme']=='date'}
    groups = {r['path']:r['group'] for r in split if r['scheme']=='image'}
    group_n = Counter(groups.values())
    july = {p for p,r in dates.items() if r['date']=='2015-07-01'}
    films = {p for p,r in dates.items() if r['fold']=='3' and r['label']=='films'}
    all_source = sorted(p for p,r in dates.items() if r['fold']!='3' and r['label']=='films')
    require((len(july),len(films),len(all_source))==(50,57,174),'Folds')
    require(all(dates[p]['fold']=='3' and dates[p]['label']=='porous' for p in july),'July split')
    marked, ranks, costs, original = historical(july,films)
    fields = metadata(source,manifest,sorted(idx[p] for p in july))
    gray = load(old,'detail',l2)
    raw = load(new,'raw',l3)
    banks = read(V3/'banks.csv',l3['banks'])
    bank = {r['path'] for r in banks if (r['fold'],r['cal_fold'])==('3','0')}
    require(bank=={p for p in all_source if dates[p]['fold']!='0'},'Original bank')
    mask = np.array([p in bank for p in all_source])
    vectors = raw[[idx[p] for p in all_source]]
    for p in sorted(july|films):
        i = idx[p]
        d = np.linalg.norm(vectors-raw[i],axis=1)
        require(abs(sorted(d[mask])[4]-original[p]) < 1e-10, ('d5',p))
        if p in films:
            continue
        near = np.argsort(d,kind='stable')[:5]
        nn = [all_source[j] for j in near]
        photo = gray[i]
        yield dict(path=p, row=i, group=groups[p], group_n=group_n[groups[p]],
                   flags=marked[p], persistent=int(marked[p]==0), **fields[i],
                   brightness=photo.mean(), contrast=photo.std(),
                   raw_median_rank=ranks[('raw','median'),p], original_d5=original[p],
                   source_d1=d[near[0]], source_d5=d[near[-1]],
                   nn_rows='|'.join(str(idx[q]) for q in nn),
                   nn_days='|'.join(dates[q]['date'] for q in nn),
                   min_fp=min(costs[p].values()), feasible_orders=sum(n<=2 for n in costs[p].values()),
                   **costs[p])


def summarize(rows):
    hard = [r for r in rows if r['persistent']]
    require(len(hard)==11,'11 misses')
    reference = read(V3/'summary.csv', '42657d3d30ff2233fb6f8744d4b70efd8a641acf4eb677e47aec7a520347ac87')
    for item in reference:
        key = 'fp_' + item['method'] + '_' + item['rule']
        require(sum(r[key]<=2 for r in rows)==int(item['july_roc_max']),key)
    print('Matched all 20 historical July ROC ceilings')
    for wd in (None,3.1,3.6,3.7):
        for status in (1,0):
            sub = [r for r in rows if r['persistent']==status and (wd is None or r['wd_mm']==wd)]
            if not sub:
                continue
            print('WD',wd,'persistent',status,'n',len(sub),'groups',len({r['group'] for r in sub}),
                  'magnification',Counter(r['magnification_x'] for r in sub))
            print({k:round(median(r[k] for r in sub),6) for k in
                   ['brightness','contrast','raw_median_rank','original_d5','source_d1','source_d5']})
            at250 = [r for r in sub if r['magnification_x']==250]
            if at250:
                print('At 250x', len(at250), 'median source d5', median(r['source_d5'] for r in at250))
    others = {r['group']:r for r in sorted(rows,key=lambda r:-r['row']) if not r['persistent']}
    print('Other group deduplicated',len(others),
          {k:median(r[k] for r in others.values()) for k in
           ['brightness','contrast','original_d5','source_d5']})
    print('Minimum film costs',Counter(r['min_fp'] for r in hard))
    print('Per-order ROC ceilings',
          {k:sum(r[k]<=2 for r in hard) for k in hard[0] if k.startswith('fp_')})
    for r in hard:
        print(r['row'], r['wd_mm'], r['magnification_x'], round(r['raw_median_rank'],4),
              r['min_fp'], r['feasible_orders'], r['fp_raw_median'])


if __name__=='__main__':
    if len(sys.argv)!=5:
        sys.exit('Usage: cases.py IMAGE_ROOT V2_NPZ V3_NPZ NEW_CSV')
    records = list(build(*map(Path,sys.argv[1:4])))
    summarize(records)
    with Path(sys.argv[4]).open('x',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
