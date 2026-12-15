# 第二輪：以「乾淨全幅基準」為新對手，事前規格

寫於 2026-12-15 UTC 19:55，在本輪任何方法看到 test 分數之前定稿。仍與 ChatGPT 的 `evidence/` 分開，只用本資料夾與 `sem01_inputs/`。

## 為什麼有第二輪

第一輪的 S1（完全去除註記列）顯示：全幅亮度/對比基準 M1 已達 AUROC 0.838，PatchCore 式 M4 是 0.850，兩者差 +0.011，區間跨零。也就是說目前沒有任何方法顯著勝過最簡單的基準。這一輪的問題是：加入經典紋理特徵或把互補的分數結合，能不能顯著勝過 M1（S1）。

## 輸入（固定）

與 S1 相同：灰階、保留上方 78% 的列（所有影像的註記列都被去除，見 `../results/bar_tops.json`），不做中央裁切。切分沿用 SEM-01 manifest。

## 依據的論文

- T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns", IEEE TPAMI 24(7), 2002. [IEEE 1017623](https://ieeexplore.ieee.org/document/1017623)。借用：旋轉不變 uniform LBP，多個 (P, R) 尺度。
- R. M. Haralick, K. Shanmugam, I. Dinstein, "Textural Features for Image Classification", IEEE Trans. SMC 3(6), 1973. [NASA ADS/NTRS 紀錄](https://ntrs.nasa.gov/citations/19740036331)。借用：灰階共生矩陣（GLCM）統計量。
- 第一輪已引用的 PatchCore（Roth et al., CVPR 2022）提供 M4。

## 方法（共 3 個，全部事前固定）

- R1 紋理 kNN：S1 畫面縮到 448×262、轉 uint8。特徵 = uniform 旋轉不變 LBP 直方圖（(P,R) = (8,1)、(16,2)、(24,3)，共 54 維，正規化為比例）+ GLCM（距離 1、2、4，角度 0°、45°、90°、135° 取平均，32 個灰階；contrast、dissimilarity、homogeneity、energy、correlation、ASM 共 18 維）+ 亮度平均與標準差，共 74 維。用 train 薄膜的平均與標準差標準化。分數 = 到最近 5 張 train 薄膜的平均歐氏距離。
- R2 分數融合 M1 + M4：直接用第一輪 S1 已鎖定的 M1、M4 分數。各自用 61 張 val 薄膜分數的平均與標準差做 z 分數，相加。不重新訓練任何東西。
- R3 分數融合 M1 + M4 + R1：同 R2 的做法，三者 z 分數相加。

## 門檻與指標

與第一輪相同：門檻 = val 薄膜分數的 95 百分位（higher），嚴格大於才標記。主指標為 test 影像 AUROC。本輪的主要比較是「Rk − M1（S1）」，另報「Rk − M4（S1）」，皆為 2,000 次類別內配對 bootstrap、seed 42。

## 必須先說的限制

- 這是同一批 230 張 test 影像第三次被用來評估（SEM-01、第一輪、第二輪）。資料集裡已沒有沒用過的薄膜或多孔影像，所以無法換新的 test。重複使用 test 會讓「挑到剛好在這批上表現好的方法」的風險變高，本輪任何勝出都只能算「值得在新資料上驗證」。
- 3 個方法沒有多重比較校正。
- 標籤是影像類別，不是缺陷。

## 變更紀錄

（尚無）
