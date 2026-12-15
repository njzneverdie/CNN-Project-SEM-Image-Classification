# Claude 改進實驗：事前規格（SEM-01 的延伸）

寫於 2026-12-15 UTC 12:40，在任何改進方法看到 test 分數之前定稿。這個資料夾是 Claude 的工作，和 ChatGPT 做的 `evidence/`（SEM-01）完全分開：不修改它的任何檔案，只唯讀使用它的 `results/manifest.csv`（切分）與 `results/scores.csv`（原 AE 與基準的 test 分數，作為對照）。

## 要解決的兩個問題（來自 SEM-01 的結果）

1. 中央裁切把結構切掉。SEM-01 的失敗案例是多孔結構集中在左邊，80% 中央正方形把它切掉，模型只看到平滑區。另外裁切仍保留部分儀器註記列。
2. AE 和亮度/對比基準沒有可靠差異。AUROC 差 +0.035，95% 區間 [−0.065, +0.132] 跨零；且 AE 在 test 薄膜誤報 12/61。

## 依據的論文與借用的做法

- Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (PatchCore), CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265) · [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)。借用：ImageNet 預訓練網路中間層 patch 特徵、正常樣本記憶庫、greedy coreset 抽樣、最近鄰距離為 patch 分數、影像分數取 patch 分數最大值。
- Napoletano, Piccoli, Schettini, "Anomaly Detection in Nanofibrous Materials by CNN-Based Self-Similarity", Sensors 2018. [PMC5795842](https://pmc.ncbi.nlm.nih.gov/articles/PMC5795842)。依據：在 SEM 影像上，ImageNet 預訓練 CNN 特徵加上對正常 patch 字典的距離可以用於異常偵測。
- Bergmann et al., "Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders", VISAPP 2019. [arXiv:1807.02011](https://arxiv.org/abs/1807.02011)。借用：AE 改用 SSIM 損失與 SSIM 殘差當分數，因為逐像素 MSE 對結構差異不敏感、對亮度偏移過度敏感。
- Gong et al., "Memorizing Normality to Detect Anomaly" (MemAE), ICCV 2019. [arXiv:1904.02639](https://arxiv.org/abs/1904.02639)。只作為解釋：AE 泛化太好時也能重建異常，重建誤差就分不開。本實驗不實作 MemAE。

## 資料與切分（不變）

NFFA-EUROPE SEM v1.0 的 Films_Coated_Surface 與 Porous_Sponge，沿用 SEM-01 的 manifest：train 181 薄膜、val 61 薄膜、test 61 薄膜 + 169 多孔。不新增資料、不改切分。

## 新的輸入（修問題 1）

灰階，丟掉最底下 12% 的列（1024×768 影像保留第 0 到 675 列），這個比例只看了 train 薄膜決定，用來整個移除儀器註記列。不做中央裁切，保留全寬。

## 方法（全部事前固定，共 4 個新方法）

- M1 全幅基準：全幅縮到 224×148（Lanczos），切 18 塊 64×64（x 起點 0,32,…,160；y 起點 0,42,84）。每塊算亮度平均與標準差，用 train 薄膜所有塊的平均與標準差標準化，分數為兩個 z 平方和；影像分數取 18 塊最大值。
- M2 全幅 AE：SEM-01 同一個 AE 架構與訓練設定（Adam 1e-3、MSE、15 epochs、batch 32、依 val MSE 選最早最低點），只是輸入換成 M1 的 18 塊。影像分數取 18 塊重建 MSE 最大值。
- M3 全幅 SSIM-AE：同架構，損失改為 1 − SSIM（`tf.image.ssim`，11×11 高斯窗，Bergmann 的設定），依 val 的平均 (1 − SSIM) 選 epoch；塊分數 = 1 − 該塊 SSIM，影像分數取最大值。注意：架構沿用既有 AE，不是 Bergmann 論文的架構。
- M4 PatchCore 式：全幅縮到 448×296，灰階複製成 3 通道，Keras ImageNet ResNet50（PatchCore 原文用 WideResNet50，Keras 沒有，以 ResNet50 代替）。取 `conv3_block4_out`（stride 8）與 `conv4_block6_out`（stride 16，雙線性上採樣到 stride 8），各自 3×3 平均池化後串接。記憶庫來自 train 薄膜所有位置，以 greedy k-center coreset（先隨機投影到 128 維，seed 42）選 10,000 個。patch 分數為到記憶庫最近鄰的 L2 距離，影像分數取最大值。不做 PatchCore 的影像分數重加權。

M2、M3 用 seed 42 作為主要結果，另跑 seed 43、44 只報穩定性，不拿來挑最好的。

## 門檻與指標（與 SEM-01 相同）

每個方法的門檻 = 61 張 val 薄膜分數的 95 百分位（higher），嚴格大於才標記。主指標為 test 影像 AUROC（多孔為正、平手半分）；另報 TP/FP/TN/FN、多孔 recall、薄膜誤報率。每個新方法對原 AE 與原基準各算配對 AUROC 差的 95% bootstrap 區間（2,000 次、類別內重抽、seed 42，與 SEM-01 相同方法）。

一共比較 4 個新方法，沒有做多重比較校正，任何單一區間不跨零都只能算「值得再驗證」。

## 失敗案例規則

對 AUROC 最高的新方法，取被漏判（分數 ≤ 門檻）的多孔影像中分數最低的一張；若沒有漏判，取分數最高的誤報薄膜。

## 不聲稱

不聲稱缺陷偵測、缺陷定位、跨試片或跨批次泛化。標籤是影像類別。PatchCore 用了 ImageNet 預訓練權重，這是外部資訊，與 SEM-01 的「不用預訓練權重」不同，比較時要註明。

## 變更紀錄

- 2026-12-15 13:51 UTC，主實驗跑完、已看過 test 結果後：
  1. `improve.py` 新增 `m4_heatmap()`（只供 `figure.py` 畫熱圖），並把裁切比例改成可由環境變數 `KEEP_FRAC` 設定；預設值與主實驗完全相同，主實驗的分數未重算也未改動。
  2. 畫失敗案例時發現：很多影像的儀器註記列起點在第 600 到 660 列，12% 的裁切沒有把它完全移除。因此追加敏感度分析 S1：`KEEP_FRAC=0.78`（保留到第 599 列，所有偵測到的註記列都起於第 600 列之後，見 `results/bar_tops.json`）。S1 是看過結果後才定的，只用來檢查主結果是否靠註記列，不取代主結果。
- 2026-12-15 15:10 UTC：只把兩處數字範圍的連接號改成「到」（排版），內容未變。因此本檔目前的 SHA-256 與 `results/lock.json` 記錄的 `protocol_sha256` 不同。
