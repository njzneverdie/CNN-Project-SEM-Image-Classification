# SEM-06｜在六張誤報預算下提高多孔影像命中

2026-12-16，洛杉磯。這份筆記依第五輪已封存的結果查找原始論文，沒有讀取第六輪測試分數。下列是可驗證假設，真正實施的方法和參數以[第六輪預先規則](PROTOCOL.md)為準。所有研究結論限於影像類別，沒有位置或缺陷真值。

**先檢驗排序，再檢查校準。** [第五輪](../v5/REPORT.md)原圖錨點命中 26/71、誤報 3/136。即使已知後期標籤，沿用該分數任選一個門檻、讓同分同進退，在最多 6 張誤報下也只能命中 36 張。這已是當時 27 組固定比較的最高值。要保住 40/71，就需要改變相對排序或另訂取得參考標籤的情境。只在舊分數上尋找新門檻無法補足缺口。

## 一、先把「低誤報」定義清楚

以多孔為正類、薄膜為負類，沿用 2015 年時間邊界。136 張薄膜中，6 張誤報為 4.41%，7 張為 5.15%。主評估使用事先固定的規則，保留 71 張多孔、136 張薄膜全部原圖。每一個方法至少區分下列三種數字。

| 量測 | 它回答的問題 | 不能用來做什麼 |
|---|---|---|
| 固定門檻的命中與誤報 | 只使用早期資料設定後，實際有多少張命中和誤報？是否同時達到至少 40 張命中、至多 6 張誤報？ | 在後期結果出來後重選門檻，再當成預定成績 |
| 不拆同分、誤報不超過 6 張的最多命中數 | 這一種排序本身有沒有容納 40 張命中的可能？ | 當成部署時可以取得的命中數 |
| FPR 介於 0 與 0.05 的部分 ROC 面積除以 0.05 | 低誤報區間的平均命中率有沒有改善？ | 當成某個實際門檻的命中率，或未來誤報率的保證 |

[Narasimhan 與 Agarwal，ICML 2013](https://proceedings.mlr.press/v28/narasimhan13.html)提出在指定誤報區間優化部分 ROC 面積的結構式支援向量機。其[原文圖 1 及方法](https://proceedings.mlr.press/v28/narasimhan13.pdf)說明只關注一段誤報區間的理由。[Zhu 等，ICML 2022](https://proceedings.mlr.press/v162/zhu22g.html)在[原文第 4 頁](https://proceedings.mlr.press/v162/zhu22g/zhu22g.pdf)以條件風險值（CVaR）描述著重高分負例的單側部分 AUC 目標。

**主比較以外的延伸方向。** 以下構想另列在[補充試驗規則](TAIL_PLAN.md)，與主方法分開報告。 若要學習單一線性分數，僅在早期訓練資料內比較「對所有負例平均」與「提高最高分薄膜的排序損失權重」。不拿留出的校準薄膜做難例挖掘。這只是受論文啟發的對照。除非實作了相應目標與求解程序，不能稱為重現這兩篇演算法。每輪約 60 或 65 張參考薄膜，最上方 5% 約 3 張，一個相似視野群可能主導權重，應同步查核來源日移除的影響。

### 用第五輪分數檢查指標

從[第五輪時序決策](../v5/results/decisions.csv)依 id 連結[影像標籤](../v5/cases.csv)，核對[原始總表](../v5/results/summary.csv)。對 rank 取負數，對 anchor 使用有號連續分數。分數由高到低，整組同分畫直線，用梯形面積在 FPR = 0.05 處精確截斷，最後除以 0.05。此值沒有另做隨機基線校正，理想對角線的值為 0.025。以下為本次重新計算的舊資料描述。

| 第五輪規則 | 固定命中 | 固定誤報 | 最多 6 張誤報的回溯命中上限 | 低段面積 / 0.05 |
|---|---:|---:|---:|---:|
| 原圖紋理排名 | 70 | 53 | 0 | 0.07573 |
| 原圖紋理錨點 | 26 | 3 | 36 | 0.39727 |
| 多尺度錨點 | 18 | 3 | 20 | 0.21541 |
| 局部暗區排名 | 44 | 23 | 0 | 0.07561 |

原圖紋理排名最前方的同分組就有 68 張多孔與 43 張薄膜。直線插值可以產生正的低段面積，但任何一條不拆同分的實際門檻都無法在 6 張誤報內取得命中。這是[排名飽和](../v5/SATURATION.md)的具體例子。截斷點相當於 6.8 張負例，只用於積分，不能把第 7 張誤報算作達標。

下列命令從 `codex-sem/` 讀取已發布表格，毋須影像或外部套件。計算採張數座標，先積分命中張數對誤報張數，再除以矩形面積。

```sh
python3 -B - <<'PY'
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

def rows(name):
    return list(csv.DictReader((Path("evidence/v5") / name).read_text().splitlines()))

labels = {r["id"]: r["label"] for r in rows("cases.csv")}
assert Counter(labels.values()) == {"films": 136, "porous": 71}
for method, rule in (("texture","rank"), ("texture","anchor"),
                     ("pyramid","anchor"), ("local","rank")):
    bins = defaultdict(Counter)
    seen = set()
    for r in rows("results/decisions.csv"):
        if r["setting"] == "calendar" and r["method"] == method:
            assert r["id"] not in seen
            seen.add(r["id"])
            score = F(r[rule]) * (-1 if rule == "rank" else 1)
            bins[score][labels[r["id"]]] += 1
    assert seen == set(labels)
    hits = errors = ceiling = 0
    area, stop = F(0), F(136, 20)
    for score in sorted(bins, reverse=True):
        p, n = bins[score]["porous"], bins[score]["films"]
        if n and errors < stop:
            width = min(n, stop - errors)
            area += width * (hits + F(p, 2*n) * width)
        hits += p
        errors += n
        if errors <= 6:
            ceiling = hits
    print(method, rule, ceiling, round(float(area / (stop*71)), 5))
PY
```

## 二、能否保證未來誤報低於 5%？

[Tong、Feng 與 Li，Science Advances 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)的 Neyman–Pearson 分類法在指定第一類錯誤上限下，盡量減少第二類錯誤。其保留負類的順序統計量方法要求已固定評分器、獨立於訓練的校準負例，以及未來負例與校準負例具有相同分布。當指定誤報上限 α = 0.05、超出上限的容許機率 δ = 0.05，以最大校準分數為門檻，所需最少獨立負例數為 ⌈log(δ) / log(1 − α)⌉ = 59。這個數量只對應該方法與假設。

對單一固定分數，若門檻為第 k 大校準值且只接受嚴格大於門檻的查詢，可計算二項尾端界。下表是以 α = 0.05 進行的**假想獨立單位**檢查，表內機率是超出誤報上限的界，並非影像誤報率。

| 校準數 n | 最大值門檻 | 第二大值門檻 |
|---:|---:|---:|
| 30 | 0.214639 | 0.553542 |
| 35 | 0.166083 | 0.472026 |
| 59 | 0.048495 | 0.199083 |
| 95 | 0.007651 | 0.045909 |

兩欄分別為 `0.95**n` 與 `0.95**n + n*0.05*0.95**(n-1)`。95 張來源薄膜來自 8 天，且[舊設定](../v5/PROTOCOL.md)有三套不同參考庫，分別僅有 35、30、30 張校準圖。直接合併不會得到 95 個獨立、同分布的校準單位。使用單一固定影像函數可以避免輪換分數不同的問題，仍未解決群聚與時間漂移。以一個日期的最大值作校準單位則改變了問題，控制的是一整天至少一次誤報的事件。現有六個後期薄膜日的結果應分日報告。

## 三、少數來源日與成像條件

| 原始研究 | 本案可採用的檢查 | 必須保留的限制 |
|---|---|---|
| [Gulrajani 與 Lopez-Paz，ICLR 2021，DomainBed](https://arxiv.org/pdf/2007.01434) | 將選擇模型的方法一併列入實驗規則。只允許早期日期作選擇與校準，按時間先預測再取得標籤的情境另列。 | 各種驗證程序未必排出相同順序。舊測試日已看過，這次仍屬回顧性比較。 |
| [Wang、Wu 與 Zhang，AAAI 2024，少數訓練域的理論限制](https://hongyanz.github.io/publications/AAAI_Lost.pdf) | 分開數原圖、拍攝日和子圖。保持 41 張、9 張的兩個來源多孔日分列，可另固定日等權與影像等權的對照。 | 理論下界依賴該文的分布條件，不能從中直接推出本 SEM 資料需要幾天。大量子圖無法增加獨立拍攝日。 |
| [Tsutsui 等，Materials Transactions 2025，低碳鋼 SEM 跨來源比較](https://www.jstage.jst.go.jp/article/matertrans/66/8/66_MT-M2024164/_article/-char/en) | 同一材料系統在不同電子源下分類會受影響。先核對倍率、訊號、加速電壓和來源支撐範圍，並聯合查看日期與類別。 | 該文有明確的顯微鏡來源與熱處理設定。本案沒有相同設計，不能據此歸因特定電子源或直接套用其生成式轉換。 |

[本案日期表](../v5/scale_days.csv)顯示兩個多孔來源日共 50 張。若方法要求每次移除多孔查詢自己的日期，刪除任一來源多孔日後就無法估計另一日的跨日正類錨點。應報無法估計，不把同日子圖填回參考庫。另見[既有日期敏感度](../v5/DAY_EFFECTS.md)。

## 四、在整圖平均以前保留局部訊號

[Boiman、Shechtman 與 Irani，CVPR 2008](https://www.wisdom.weizmann.ac.il/~irani/PAPERS/InDefenceOfNN_CVPR08.pdf)從局部描述子建立影像到類別的距離。[Roth 等，CVPR 2022，PatchCore](https://arxiv.org/abs/2106.08265)則建立正常類別的區塊特徵庫，[演算法原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)使用區塊近鄰距離及重加權方式產生影像級分數。這兩個方向都支持先保留局部證據，再聚合成一張圖的判定。

**本輪主假設。** 重用[第五輪同一套裁切](../v5/zoom.py)的 4×4 區塊，固定每塊先比較薄膜和多孔參考的距離，再測量是否有多個區塊支持相同判定。可參考「先平均 16 塊特徵，再算距離」的[既有 zoom4](../v5/match/summary.csv)。本輪正式對照採用原圖與多尺度錨點，另分別比較區塊分數的平均值與最大值。若要避免一個參考視野反覆占據近鄰，可先在每張參考原圖之內取最近區塊，再跨原圖取第五近鄰。最大區塊分數容易受孤立紋理影響，事先固定第四大值可要求至少四塊有較高分，代價是可能漏掉集中在少數區塊的訊號。這些局部聚合及兩類距離比是本專案的假設，沒有重現上述論文完整演算法。

## 五、特徵中心和層次的對照

[Wang 等，SimpleShot，2019，第 2 頁](https://arxiv.org/pdf/1911.04623)比較特徵中心平移與 L2 正規化。兩個向量減去同一個均值後歐氏距離不變，再對各向量正規化才會改變距離。本案的 `centered` 用兩類的來源日等權中心之中點作平移量，另以 `day_axis` 檢查投影至兩類中心連線的效果。這些類別與日期權重為本案設計。來源多孔查詢須排除自己的整個拍攝日，再重估中心，否則該日已經透過平移或投影方向影響自己的校準分數。

[Yosinski 等，NeurIPS 2014](https://arxiv.org/abs/1411.1792)比較不同網路深度的特徵可遷移性，指出高層表徵可能偏向原訓練任務。本案分開看凍結編碼器 mixed2、mixed7 與 mixed10 的均值和標準差，檢查低誤報排序是否隨深度改變。所有層別都應照實報告，不能從後期成績挑層後再假設它是預定的主方法。

所有區塊須留在父影像所屬日期。只有整張影像可計為一次判定。若同一日出現相似視野，保留影像分母並加註[對位證據](../v5/DETAIL.md)。因目前缺少獨立試片 ID、同日兩類對照與未曾檢視的未來日期，任何達標數字都只能描述這一批影像。
