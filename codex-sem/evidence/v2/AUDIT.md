# SEM-01 獨立審核｜原圖切分與儀器標註

2026-12-15，依據 [SEM-01 程式](../run.py)、[原始切分清單](../results/manifest.csv) 和現存原始 JPEG。只分析初版 472 張影像及其分組。未訓練、沒有查閱後續實驗數字，也未對外傳送資料。下方有可重現的檢查程式。這是看到第一輪結果後的探索性審核。

## 最重要的發現

**驗證與測試之間有一對薄膜影像，去除儀器資訊後內容完全相同。** 兩張都是 1024×768。解碼成灰階後共 65,086 個像素不同，差異全落在第 600–671 列，正是儀器條帶與其附近。其餘各列的像素完全相同。目視查核顯示其中一張帶儀器文字，另一張相同視野沒有該條帶。兩張圖檔名、整張灰階 SHA-256 及舊 128×128 輸入都不同，因此能通過舊檢查。

| 初版位置 | 原始檔名 |
| --- | --- |
| 驗證 | `L3_fabfcd43e9f755e4d5013feebd6ac25b.jpg` |
| 測試 | `L3_821e8a106d20a1a82c03c29d039fa354.jpg` |

這代表舊驗證和測試至少有一個重複視野。對這一對，無法推論它造成了多少分數偏差。也沒有據此認定訓練圖與測試圖有完全重複的視野。

## 不同條帶位置與視野偏差

- 初版 `preprocess` 從典型 1024×768 影像保留 x=205–818、y=77–690（座標從零開始），只涵蓋原影像面積約 47.9%。中央裁切可同時丟失邊緣形貌及保留儀器文字。這會影響兩個方法。
- 針對初版裁切的 y≥600 部分，逐列計算灰階小於 20 或大於 235 的像素比例。比例大於 85% 視為條帶候選列。**467/472 張**至少有一個候選列，中位數 39 列。第一個候選列出現最多的位置為 y=675（207 張）、607（127 張）、637（74 張）。其中第一個候選在 y=637 的比例為多孔 48/169、薄膜 26/303。條帶版型分布可能與類別有關。這項亮暗檢查只能找出可疑影像，既不能證明 467 張都有文字，也不能說模型已學會利用文字。
- 另一項交叉檢查以相鄰兩列的平均絕對灰階差找全幅最大水平跳變，471/472 張的峰值位於 y≥607。初掃將尺寸截齊 1023×767 時為 472/472。此處以每張原圖的完整尺寸為準。
- 在 x=0–1022、y=0–575 搜尋任一列含超過 5 個高彩度像素（RGB 最大與最小通道差 >65），有一張多孔圖 `L0_cb76311080eae373b4efd07e317a7543.jpg` 命中。目視確認畫面內為綠色矩形框，即使拿掉底部仍在。與 `L0_f8166b8c791c0f5e8c8e55312dfec8ce.jpg` 的視野高度近似，兩張的儀器時間標示為同日 16:45:26、16:46:13。下一輪可事先排除該有外框影像並保留排除清單，或將兩者歸為同組。

## 近似影像與切分風險

取各圖左上 1023×576 灰階區域以避開常見底部條帶，Lanczos 縮至 128×72，計算全部 111,156 個不重複影像對的 Pearson 相關係數。按門檻掃描得到以下**配對數**，並非群組數。

| 最低相關係數 | 薄膜 train–val | 薄膜 val–test | 薄膜 train–test | 多孔 test 內部 | 總計 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.900 | 5 | 2 | 0 | 7 | 14 |
| 0.950 | 1 | 1 | 0 | 6 | 8 |
| 0.990 | 1 | 1 | 0 | 4 | 6 |
| 0.999 | 0 | 1 | 0 | 3 | 4 |

下列編號依原有 manifest 資料列，去除標題並從 0 起算。0.99 是本次探索用門檻，未經標註驗證。高相關不代表試片相同，低相關也不能排除同試片不同倍率、旋轉、位移或相鄰視野。以綠框個案為例，相關 0.96077，0.99 會漏掉這一對。初掃若保留至 y=639，0.90 以上共有 206 對，截到 y=575 時降為 14 對。這反映共同條帶會明顯影響這種檢查，兩次重採樣的範圍與輸出高度也不同。

| 列編號 | 分組 | r | 上方原尺寸灰階平均絕對差（0–255） |
| --- | --- | ---: | ---: |
| 44, 235 | 薄膜 train–val | 0.992391 | 11.967 |
| 204, 276 | 薄膜 val–test | 1.000000 | 0.000 |
| 310, 463 | 多孔 test–test | 0.999611 | 8.029 |
| 311, 397 | 多孔 test–test | 0.991154 | 22.932 |
| 326, 439 | 多孔 test–test | 0.999972 | 0.249 |
| 422, 424 | 多孔 test–test | 0.999872 | 0.263 |

## 建議實驗次序

1. 先去除常見儀器區後檢查相同視野，再查近似配對。先定規則，將相似邊的連通群組整組分配，或每組僅保留按固定規則選定的一張。保留原始名稱、群組及排除記錄。不要因新分數調整近似門檻。
2. 原程式在 `fit` 以驗證 MSE 選 epoch，之後再用這 61 張驗證薄膜估計分數門檻。建議改用固定 epoch 或在訓練組內另選 epoch，保留獨立校準組。若以排序校準，61 個連續分數用第 58 小當門檻，在模型獨立於校準、樣本可交換且無同分的假設下，新影像超過它的機率是 4/62，約 6.45%。要讓理論邊際機率不超過 5%，需取第 59 小（3/62）。這項計算不能直接解釋舊模型的實測誤報率。
3. `errors` 把所有四塊重建誤差平均，可能沖淡局部結構。建議以相同切分比較去條帶中央視野與接近全寬視野，再固定視野比較平均與偏重高誤差區域的彙整法。維持相同訓練預算與評估指標，否則無法單獨歸因。
4. 薄膜測試只有 61 張，每多一次誤報就提高約 1.64 個百分點。兩個方法原始誤報率不同，命中數差不能直接解讀為同一誤報預算下的改善。保留完整 ROC 和校準後的實測誤報。多孔測試圖內部有若干近似影像，若每群保留多張，信賴區間應以群組為重抽樣單位。
5. 同一批影像已用於第一輪測試，接下來的比較需標示為探索性內部分析。重新分組與換 seed 都不能產生一份從未讀過的外部測試資料。

## 如何重現本次查核

從專案根目錄執行以下 Python 程式，依賴沿用 [SEM-01 版本](../requirements.txt)。若由兩個官方壓縮檔還原資料，將 root 換成其資料夾。程式只讀初版 manifest 與原始 JPEG，不需要模型、TensorFlow 或任何新結果。

```python
from collections import Counter
import csv
from pathlib import Path
from PIL import Image
import numpy as np

rows=list(csv.DictReader(Path("evidence/results/manifest.csv").read_text().splitlines()))
root=Path("sem_run/sem_dataset")
def fetch(i):
    with Image.open(root / rows[i]["path"]) as im:
        return im.convert("L")
x=[]; peaks=[]; bars=[]; old=[]; first=[]; color=[]
for i,r in enumerate(rows):
    g=fetch(i)
    x.append(np.asarray(g.crop((0,0,1023,576)).resize((128,72),Image.Resampling.LANCZOS)))
    a=np.asarray(g,dtype=np.int16)
    peaks.append(np.abs(np.diff(a,axis=0)).mean(axis=1).argmax())
    s=4*min(g.size)//5
    left=(g.width-s)//2
    top=(g.height-s)//2
    strip=a[600:top+s,left:left+s]
    dense=((strip<20)|(strip>235)).mean(axis=1) > .85
    bars.append(int(dense.sum()))
    first.append(int(dense.argmax()+600) if dense.any() else -1)
    old.append(np.asarray(g.crop((left,top,left+s,top+s)).resize((128,128),Image.Resampling.LANCZOS)))
    with Image.open(root/r["path"]) as raw:
        rgb=np.asarray(raw.crop((0,0,1023,576)))
        if np.max(((rgb.max(2)-rgb.min(2))>65).sum(1))>5: color.append((i,r["path"]))
tags=[r["label"]+"-"+r["split"] for r in rows]
print("Upper color",color)
print("Peak rows",Counter(peaks))
print("Correlation of ROI pair", np.corrcoef(x[304].ravel(),x[364].ravel())[0,1])
print("Dense strip rows",min(bars),np.median(bars),max(bars),Counter(first))
for tag in sorted(set(tags)):
    ids=[i for i,t in enumerate(tags) if t==tag]
    print(tag,len(ids),sum(bars[i]>0 for i in ids),Counter(first[i] for i in ids))
corr=np.corrcoef(np.asarray(x,dtype=np.float64).reshape(len(rows),-1))
for threshold in [.90,.95,.99,.999]:
    pairs=np.argwhere(np.triu(corr>=threshold,1))
    print(threshold,len(pairs),Counter((tags[i],tags[j]) for i,j in pairs))
for i,j in np.argwhere(np.triu(corr>=.99,1)):
    a,b=(np.asarray(fetch(k),dtype=np.int16)[:576,:1023] for k in [i,j])
    print(i,j,rows[i]["path"],rows[j]["path"],f"{corr[i,j]:.8f}",np.mean(np.abs(a-b)),np.sum(a!=b),np.sum(old[i]!=old[j]))
a,b=[np.asarray(fetch(k),dtype=np.int16) for k in (204,276)]
print('Difference bounds',a.shape,b.shape)
h,w=np.minimum(a.shape,b.shape)
ys,xs=np.nonzero(a[:h,:w]!=b[:h,:w])
print(ys.min(),ys.max(), xs.min(),xs.max(),len(ys))
```
