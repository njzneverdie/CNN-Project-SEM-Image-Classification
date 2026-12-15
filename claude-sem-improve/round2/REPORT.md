# 第二輪：融合三種分數，在沒用過的類別上也勝過基準

2026-12-15。事前規格：[PROTOCOL.md](PROTOCOL.md)（第二輪）、[EXTERNAL_CHECK.md](EXTERNAL_CHECK.md)（外部檢查）。輸入一律是 S1：全幅、底部註記列完全去除。

## 結論

1. 在多孔 vs 薄膜的 test 上，把全幅亮度/對比（M1）、PatchCore 式（M4）、LBP+GLCM 紋理 kNN（R1）三個分數用 val 的 z 分數相加（R3），AUROC 0.906，比 M1 多 +0.068，95% 區間 [+0.021, +0.110]。但這批 test 已被用了三次。
2. 所以用三個從沒用過的類別（Fibres 153、Powder 300、Particles 300 張）當新異常，模型、標準化、門檻全部鎖死再驗一次。合併 753 張時 R3 仍比 M1 多 +0.102，[+0.054, +0.154]，依事前寫下的規則，融合的優勢在新類別上也成立。R2（只融合 M1+M4）也成立：+0.058，[+0.008, +0.110]。
3. 但不是每一類都贏：Powder 上沒有任何方法顯著勝過 M1，PatchCore 單獨甚至較差（0.644）。Fibres 上 PatchCore 單獨就很強（0.898）；Particles 上紋理特徵最有用（0.853）。三種分數抓的是不同的東西，所以合起來比較穩。
4. 固定門檻下的命中率仍然低：合併新類別時，R3 在 val 定的門檻只抓到 34%，M1 只有 8%。val 只有 61 張薄膜，95 百分位門檻很保守。排序能力（AUROC）提升了，但「拿來當篩選器」還不夠。

![AUROC by category](results_external/auroc_by_category.png)

## 數字

多孔 test（第二輪，[metrics](results/metrics.json)）：

| 方法 | AUROC [95%] | 減 M1 [95%] | 門檻下 多孔命中 / 薄膜誤報 |
|---|---|---|---|
| M1 全幅亮度/對比 | 0.838 [0.773, 0.894] | | 29/169 · 2/61 |
| M4 PatchCore 式 | 0.850 [0.783, 0.904] | +0.011 [−0.047, +0.064] | 64/169 · 5/61 |
| R1 LBP+GLCM kNN | 0.780 [0.707, 0.851] | −0.059 [−0.153, +0.036] | 18/169 · 2/61 |
| R2 融合 M1+M4 | 0.880 [0.820, 0.933] | +0.042 [+0.010, +0.074] | 80/169 · 4/61 |
| R3 融合 M1+M4+R1 | 0.906 [0.847, 0.954] | +0.068 [+0.021, +0.110] | 69/169 · 4/61 |

外部檢查（負例都是同 61 張 test 薄膜，[metrics](results_external/metrics.json)）：

| 方法 | Fibres | Powder | Particles | 合併（減 M1） |
|---|---|---|---|---|
| M1 | 0.682 | 0.727 | 0.763 | 0.732 |
| M4 | 0.898 | 0.644 | 0.796 | 0.756（+0.024 [−0.048, +0.096]） |
| R1 | 0.806 | 0.761 | 0.853 | 0.807（+0.074 [−0.006, +0.159]） |
| R2 | 0.881 | 0.710 | 0.825 | 0.790（+0.058 [+0.008, +0.110]） |
| R3 | 0.894 | 0.761 | 0.879 | 0.835（+0.102 [+0.054, +0.154]） |

選圖紀錄：Powder 排除 1 張重複、29 張註記列位置高於裁切線；Particles 排除 4 張註記列位置不合。PatchCore 記憶庫重建後與 S1 鎖定的雜湊相同，61 張 test 薄膜的五種分數也與第二輪一致（程式內 assert）。

## 測了什麼、沒測什麼

測了：鎖定的分數在三個新類別上的排序能力，與它們相對最簡單基準的配對差。

沒測：
- 負例仍是同一批 61 張 test 薄膜，只有正例是新的；薄膜本身沒有新的 held-out。
- Powder 和 Particles 是隨機抽樣（seed 42），不是全部。
- 這是「類別新穎性」的排序，不是缺陷偵測；也沒有試片或批次 ID。
- 融合權重是事前固定的等權 z 分數，沒有調整；也沒試其他融合方式。
- 3 個新方法沒有多重比較校正。

## 引用

- T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns", IEEE TPAMI 24(7), 2002. [IEEE Xplore 1017623](https://ieeexplore.ieee.org/document/1017623)
- R. M. Haralick, K. Shanmugam, I. Dinstein, "Textural Features for Image Classification", IEEE Trans. Systems, Man, and Cybernetics SMC-3(6), 1973. [NTRS 19740036331](https://ntrs.nasa.gov/citations/19740036331)
- K. Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
