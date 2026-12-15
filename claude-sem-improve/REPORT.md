# 用論文方法修 SEM-01：最大的進步來自「看對區域」，不是換模型

2026-12-15。這是 Claude 的延伸實驗，與 ChatGPT 做的 SEM-01（`evidence/`）分開。SEM-01 的切分、test 影像與原分數都沒有改，這裡只唯讀使用。事前規格見 [PROTOCOL.md](PROTOCOL.md)。

## 結論

1. 把輸入從「80% 中央正方形」改成「全幅、去掉底部儀器註記列」，連最簡單的亮度/對比基準都從 AUROC 0.689 升到 0.838（S1，差 +0.149，95% 區間 [+0.083, +0.215]）。SEM-01 的失敗案例指出的問題是真的。
2. PatchCore 式方法（ImageNet ResNet50 特徵 + 正常記憶庫 + 最近鄰）在主實驗拿到 0.891，看起來大勝。但主實驗的 12% 裁切沒把註記列切乾淨；把註記列完全移除（S1）後，PatchCore 降到 0.850，和全幅基準 0.838 已經分不開（差 +0.011，[−0.047, +0.064]）。主實驗裡 PatchCore 的優勢有相當一部分來自註記列，而不是材料形貌。
3. 既有 AE 換成全幅輸入只小幅改善（0.724 → 0.742 至 0.747，三個 seed 很穩），在 S1 反而顯著輸給全幅基準（−0.096，[−0.185, −0.007]）。
4. SSIM 損失的 AE（Bergmann 2019）在這裡幾乎是隨機（0.508 至 0.525）。一個合理解釋：SSIM 對局部亮度與對比做了正規化，而這兩類影像最主要的差異剛好就是亮度與對比，這是推測，沒有另外驗證。

一句話：這份資料上，「看哪裡」比「用什麼模型」重要，而且要小心儀器註記這種捷徑。

![Primary vs S1 ROC](results/roc_primary_vs_s1.png)

## 結果表（同一批 230 張 test：61 薄膜、169 多孔）

| 方法 | 主實驗 AUROC [95%] | S1 去除註記列 AUROC [95%] | S1 在 val 門檻下 多孔命中 / 薄膜誤報 |
|---|---|---|---|
| SEM-01 基準（中央裁切） | 0.689 [0.620, 0.754] | 同左 | 40/169 · 0/61 |
| SEM-01 AE（中央裁切） | 0.724 [0.642, 0.800] | 同左 | 63/169 · 12/61 |
| M1 全幅基準 | 0.769 [0.702, 0.829] | 0.838 [0.773, 0.894] | 29/169 · 2/61 |
| M2 全幅 AE（seed 42；43、44 相差 ≤0.003） | 0.747 [0.668, 0.826] | 0.742 [0.660, 0.822] | 57/169 · 11/61 |
| M3 全幅 SSIM-AE（seed 42） | 0.516 [0.420, 0.617] | 0.525 [0.428, 0.626] | 18/169 · 7/61 |
| M4 PatchCore 式 | 0.891 [0.831, 0.939] | 0.850 [0.783, 0.904] | 64/169 · 5/61 |

配對差（2,000 次類別內 bootstrap）：

| 比較 | 主實驗 | S1 |
|---|---|---|
| M4 − SEM-01 AE | +0.167 [+0.079, +0.257] | +0.126 [+0.033, +0.218] |
| M4 − M1（同樣全幅輸入） | +0.122 [+0.056, +0.189] | +0.011 [−0.047, +0.064] |
| M1 − SEM-01 基準 | +0.081 [+0.028, +0.133] | +0.149 [+0.083, +0.215] |
| M2 − M1 | −0.022 [−0.122, +0.084] | −0.096 [−0.185, −0.007] |

精確數字：[主實驗 metrics](results/metrics.json) · [S1 metrics](results_s1/metrics.json) · [逐圖分數](results/scores.csv)。

在固定門檻下，S1 的全幅基準 AUROC 雖高，但 val 定出的門檻很保守，只命中 29/169；PatchCore 命中 64/169、誤報 5/61。排序能力相近，但在這組門檻下的操作點不同。

## 失敗案例

![failure cases](results/failure_cases.png)

- 上排是 SEM-01 的失敗圖（多孔結構集中在左緣）。改成全幅後各方法分數都上升，但 M4 仍以 31.9 對門檻 32.9 漏判，所以「全幅」沒有救回這一張。熱圖的高分區確實落在左緣結構上。
- 下排是事前規則選出的 M4 失敗圖：整張是均勻的多孔紋理，2,000 倍。它的每個位置都和薄膜記憶庫裡的某些紋理距離很近（最高分 22.4，門檻 32.9）。影像類別標籤說它是多孔，但在 patch 層級，它和某些顆粒狀薄膜看起來相似。也可以看到：這張圖的註記列在第 676 列以上，主實驗的裁切線（黃線）在它下面，註記列沒被去掉，這正是追加 S1 的原因。
- 熱圖邊緣有一圈較高的值，可能是 ResNet 的邊界填補效應，沒有另外處理。

## 測了什麼、沒測什麼

測了：同一切分、同一 test 影像下，4 個依論文改的方法 vs SEM-01 兩個方法的影像級排序與固定門檻表現；AE 三個 seed 的穩定性；PatchCore 記憶庫重建後兩張圖的分數逐位一致（[replay_check.json](results/replay_check.json)）；另在全新 venv 只照 README 的步驟重跑主實驗，`metrics.json`、`scores.csv`、`validation.csv`、`failure.json` 與本資料夾的結果逐位元相同（同一台雲端 Linux CPU）。

沒測：
- 缺陷偵測或定位。標籤是影像類別（薄膜 vs 多孔），不是缺陷。
- 跨試片、跨批次、跨儀器泛化。資料沒有這些 ID。
- S1 是看過主結果後才加的分析，不是事前規格；4 個新方法也沒做多重比較校正。
- M4 用了 ImageNet 預訓練權重（外部資訊），SEM-01 刻意不用。
- 註記列去除後仍可能有其他成像捷徑（例如不同實驗室、倍率分布不同）。這兩類影像的倍率分布沒有檢查。
- 只在雲端 Linux CPU 環境跑過；沒在 Mac 或其他版本函式庫上重跑，數值可能有細微差異。

## 引用

- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler, "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
- P. Napoletano, F. Piccoli, R. Schettini, "Anomaly Detection in Nanofibrous Materials by CNN-Based Self-Similarity", Sensors 18(1):209, 2018. [PMC5795842](https://pmc.ncbi.nlm.nih.gov/articles/PMC5795842)
- P. Bergmann, S. Löwe, M. Fauser, D. Sattlegger, C. Steger, "Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders", VISAPP 2019. [arXiv:1807.02011](https://arxiv.org/abs/1807.02011)
- D. Gong et al., "Memorizing Normality to Detect Anomaly: Memory-augmented Deep Autoencoder for Unsupervised Anomaly Detection", ICCV 2019. [arXiv:1904.02639](https://arxiv.org/abs/1904.02639)
- 資料：R. Aversa, M. H. Modarres, S. Cozzini, R. Ciancio, NFFA-EUROPE SEM Dataset (2018), [b2share](https://b2share.eudat.eu/records/qtq9v-ys023)，CC BY 4.0（依 SEM-01 README 所引的紀錄頁）。
