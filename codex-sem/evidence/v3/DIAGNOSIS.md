# 50 張全漏的兩個原因

2026-12-15。只檢查 [SEM-02 分數](../v2/results/predictions.csv) 中的 `date / fold 3 / detail`，也就是高解析度全圖 5-NN 和原本的日期切分。這是舊結果的事後診斷，沒有看第三輪分數、改動原門檻或選擇新門檻。

**原本的校準門檻高於該折所有測試分數。即使已知測試標籤，保留原排序並嚴守該折 5% 誤報上限，單一門檻也最多只救得回 4/50。** 前者說明為何零命中，後者衡量只改門檻能做到多少。

## 一、校準日的高分尾端讓門檻失去作用

固定使用同一個 118 張薄膜的參考庫，距離第 5 個近鄰越遠，分數越高。以下分數均取自相同一折，不混用其他折的參考庫。

| 角色 | 拍攝日期數 | 張數 | 分數中位數 | 最高分 |
| --- | ---: | ---: | ---: | ---: |
| 建庫薄膜，庫內回查 | 8 | 118 | 0.288357 | 0.494111 |
| 校準薄膜，2016-02-03 | 1 | 56 | 0.460522 | 0.636197 |
| 測試薄膜 | 5 | 57 | 0.394554 | 0.601069 |
| 測試多孔，2015-07-01 | 1 | 50 | 0.506256 | 0.604710 |

庫內回查只為描述參考庫，用每張圖查詢原庫會把自己計入近鄰，而且庫內還有同日照片，分數容易偏低。它不能當作新影像的效能估計。其餘三列的查詢不含自身。校準薄膜與測試薄膜的中位數相差約 0.0660，五個測試薄膜日期的中位數則從 0.245894 到 0.494495。日期與樣品、倍率或儀器條件的作用無法分離。

[當時的規則](../v2/score.py) 以 (1 + 校準分數不小於測試分數的張數) / 57 ≤ 0.05 判定。測試圖必須嚴格超過第二高的校準分數 **0.635028**。校準組有四張分數高於所有多孔圖，連最高分多孔圖的 p 值都達 5/57 ≈ 0.0877。最終 0/50 命中、0/57 誤報。56 張校準影像只來自一天，沒有 56 個獨立拍攝日的資訊。

## 二、全部樣本的排序表現掩蓋了低誤報區的重疊

多孔分數高於薄膜的配對有 2,278/2,850，無同分，AUROC 為 0.7993。若只允許最多 2/57 個薄膜誤報，第三高的薄膜分數就是比較界線。僅有 4 張多孔圖在它之上。第 5 張需要至少 3 個誤報，剛好跨過 5% 的限制。

| 要命中的多孔圖至少有 | 原排序下最少誤報薄膜數 | 該折誤報率 |
| ---: | ---: | ---: |
| 1/50 | 0/57 | 0.0% |
| 4/50 | 2/57 | 3.5% |
| 5/50 | 3/57 | 5.3% |
| 10/50 | 3/57 | 5.3% |
| 25/50 | 13/57 | 22.8% |
| 50/50 | 24/57 | 42.1% |

這張表是測試 ROC 的事後界限，不是可部署的門檻建議。若追求半數命中，13 個最低必要誤報中，7 個來自 2016-02-08、5 個來自 2016-02-10、1 個來自 2013-08-23。任何保留原排序的嚴格單調變換搭配單一門檻，都無法突破表中的界限。若新方法要在同折 5% 誤報預算內超過四張，必須讓多孔圖相對於高分薄膜的次序改變。整體 AUROC 提升未必足夠。

## 重現

在 `codex-sem/` 執行，需 NumPy。最後一段使用 [SEM-02 編碼程式](../v2/encode.py) 的凍結快取，並比對 [design.json](../v2/results/design.json) 的陣列雜湊。若快取在其他路徑，請調整檔名。只要用現有 CSV 重算測試界限，執行至 `print("reference"...)` 即可。

```python
from pathlib import Path
import csv, hashlib, json
import numpy as np
p = Path("evidence/v2/results")
def rows(name):
    return list(csv.DictReader((p/name).read_text().splitlines()))
split = {r["path"]: r for r in rows("splits.csv") if r["scheme"]=="date"}
data = [r for r in rows("predictions.csv")
        if (r["scheme"], r["fold"], r["method"])==("date","3","detail")]
dates = {k: v["date"] for k,v in split.items()}
train = [k for k,v in split.items() if v["label"]=="films" and v["fold"] in ("1","2")]
def scores(role,label):
    return np.array([float(r["score"]) for r in data if r["role"]==role and r["label"]==label])
c, f, t = scores("cal","films"), scores("test","films"), scores("test","porous")
print("n, median, max")
def describe(name,v):
    print(name, len(v), round(float(np.median(v)),6), round(float(np.max(v)),6))
for name,v in [("cal",c),("film",f),("porous",t)]:
    describe(name,v)
for day in sorted({dates[r["path"]] for r in data}):
    v = [float(r["score"]) for r in data if dates[r["path"]]==day]
    describe(day,v)
    if day not in ("2015-07-01","2016-02-03"):
        print("FP at ≥25/50",sum(np.array(v)>=np.sort(t)[-25]))
print("cutoff",np.sort(c)[-((len(c)+1)//20)],"min p",(1+sum(c>=max(t)))/(1+len(c)))
print("pair wins, ties, pairs",np.sum(t[:,None]>f),np.sum(t[:,None]==f),len(t)*len(f))
print("test ROC diagnostic only",sum(t>np.sort(f)[::-1][len(f)//20]),sum(f>=np.sort(t)[-25]))
print("rank curve",[(k,int(sum(f>=np.sort(t)[-k]))) for k in [1,4,5,10,25,50]])
print("reference",len(train),len({dates[k] for k in train}))
x = np.load("sem_run/second/features.npz")["global_high"]
assert hashlib.sha256(x.tobytes()).hexdigest()==json.loads((p/"design.json").read_text())["features"]["global_high"]
ix = {r["path"]: i for i,r in enumerate(rows("../../results/manifest.csv"))}
bank = x[[ix[k] for k in train]].astype(float)
def d5(key):
    return np.sort(np.linalg.norm(bank-x[ix[key]],axis=1))[4]
assert max(abs(d5(r["path"])-float(r["score"])) for r in data)<1e-10
describe("train",[d5(k) for k in train])
for day in sorted({dates[k] for k in train}):
    describe(day,[d5(k) for k in train if dates[k]==day])
```

核對時曾把舊 manifest 路徑少寫一層，讀取失敗。修正為 `evidence/results/manifest.csv` 後，以原特徵直接算歐氏距離並排序，確認 56 張校準圖與 107 張測試圖的分數皆與輸出相符，絕對差小於 1e-10。
