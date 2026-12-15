# claude-sem-improve

Claude 的延伸實驗：用論文方法修 SEM-01（ChatGPT 在 `evidence/` 做的薄膜 vs 多孔比較）找出的問題。這個資料夾自成一體，不修改 `evidence/` 的任何檔案，只唯讀使用它的 `results/manifest.csv`、`results/scores.csv`、`results/lock.json`、`results/failure.json`；這四個檔的原樣複本放在 [sem01_inputs/](sem01_inputs/)，所以本資料夾可以單獨重跑。

- 結果與限制：[REPORT.md](REPORT.md)
- 事前規格與事後變更紀錄：[PROTOCOL.md](PROTOCOL.md)
- 第二輪（紋理特徵、分數融合、用沒用過的類別做外部檢查）：[round2/REPORT.md](round2/REPORT.md)

## 重跑

需要 Python 3.13、NFFA-EUROPE SEM v1.0 的 `Films_Coated_Surface/` 與 `Porous_Sponge/`（[b2share](https://b2share.eudat.eu/records/qtq9v-ys023)，CC BY 4.0）。SEM-01 的切分已附在 `sem01_inputs/`。第一次執行會從 storage.googleapis.com 下載 Keras 的 ResNet50 ImageNet 權重（約 95 MB）。在 4 核 CPU 上主實驗約 70 分鐘，主要花在 PatchCore 的 coreset。

```sh
cd claude-sem-improve
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
DATA=/path/to/folder_with_both_class_folders
python improve.py "$DATA" sem01_inputs out_primary                 # 主實驗
KEEP_FRAC=0.78 python improve.py "$DATA" sem01_inputs out_s1       # S1：完全去除註記列
python figure.py "$DATA" sem01_inputs out_primary                  # ROC、失敗熱圖、記憶庫重跑核對
# 第二輪（需要上面的 results_s1/，已附在本資料夾）
KEEP_FRAC=0.78 python round2/round2.py "$DATA" sem01_inputs results_s1 out_r2
# 外部檢查：EXT 為含 Fibres/Powder/Particles 的資料夾，清單見 round2/results_external/candidate_list.txt
KEEP_FRAC=0.78 python round2/external_check.py "$DATA" "$EXT" round2/results_external/candidate_list.txt out_ext
```

`improve.py` 一開始會用 SHA-256 核對每張影像與 SEM-01 的 manifest 一致；輸出資料夾必須不存在，避免覆寫。

## 檔案

| 檔案 | 內容 |
|---|---|
| `improve.py` | M1 全幅基準、M2 全幅 AE、M3 SSIM-AE、M4 PatchCore 式，與評估 |
| `figure.py` | ROC、失敗案例熱圖、M4 記憶庫重建與分數核對 |
| `results/` | 主實驗：lock（門檻與雜湊，在看 test 前寫入）、metrics、逐圖分數、val 分數、失敗案例、圖 |
| `results_s1/` | S1 敏感度分析的同類輸出 |
| `results/bar_tops.json` | 每張影像偵測到的註記列起始列，用來定 S1 的 0.78 |

影像資料不包含在這裡，請從原始來源下載。
