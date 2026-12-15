# SEM-05 影像變換、裁切與原圖對應檢查

2026-12-15 在獨立工作目錄，以 [check_views.py](check_views.py) 讀取 JPEG 原檔。原圖清單共有 472 張，其中 352 張有日期。依 2015-01-01 切得 207 張後期影像，與 [三次輪換的 calendar 測試名單](../v4/forward/roles.csv) 逐一相符。鎖定 [補充設計](FOLLOW_UP.md)、三份程式與三份資料清單的 SHA-256。沒有改動來源、模型或門檻。

| 路徑 | 原圖與條件 | 比對的視圖 | 觀察結果 |
|---|---:|---:|---|
| [zoom.py](zoom.py) 原始裁切 | 有日期的 352 張 | 7,040 | 每張 4 + 16 個子圖，像素與原圖順序均相符 |
| [perturb.py](perturb.py) 變換及裁切 | 207 張 × 7 組，共 1,449 次 | 30,429 | 1,449 張全圖縮圖、5,796 張二分格、23,184 張四分格均相符 |
| 另一個乾淨環境的原生全圖縮圖 | 207 張未變換對照 | 207 | 與第四輪重跑存下的 `v2.npz` 中 `detail` 逐張雜湊相符 |

這些視圖包含同一張原圖的不同裁切與重複傳入，不能相加當成獨立樣本。首次驗收時正式擾動快取尚未生成，下列快取格式試驗與正式批次結果分開記錄。

## 如何排除裁切或批次錯置

1. 每次先驗證 JPEG 檔案雜湊。獨立路徑在轉灰階後用 NumPy 取第 32 至 543 列與第 0 至 1022 欄。先在 1,023 × 512 的範圍比較變換，再比較縮放後每個 uint8 像素。亮度以有號整數加減 20 後截斷，Gamma 用逐值純量冪次及四捨六入五成雙，180° 旋轉用陣列轉兩次直角。額外測 0 至 255 斜坡和黑白階梯。線性斜坡模糊後有可能因取整仍相同，另檢查階梯兩側確實柔化。
2. 全圖直接縮至 384 × 192。分格路徑先重採樣到 1,024 × 512，再以陣列重排取出 2 × 2 或 4 × 4 格，每格分別為 512 × 256 或 256 × 128。縮小或放大單格前，逐張拼回比對整幅 1,024 × 512 陣列，包含接縫與四條外緣。覆蓋性指這個重採樣平面，無法保證重採樣保留原來的全部細節。
3. 對照正式程式時，從雜湊鎖定的 `zoom.build` 語法樹取出未命中快取時的裁切到向量重排段落。另一條路直接呼叫 `perturb.encode_batch`。以逐圖核對像素的替身取代神經網路，並略過局部對比計算。每個視圖在原圖批次內各占 6,208 維向量中唯一的位置，位置不能流入相鄰原圖。檢查 12 個視圖的小批次、跨原圖的切點、最後原圖批次的 4 張或 3 張，以及擾動末批 63 個視圖剩下的 3 個。
4. 變換路徑每張的 21 個位置應分別得到 1 個 1、4 個 0.5、16 個 0.25，再整體除以 √3。以絕對容差 1e−12 比較融合向量，另核對原生位置、原圖 ID 與每張第一個視圖的雜湊。兩條路共 37,469 次視圖檢查皆通過。

## 重跑

在 `codex-sem/` 下執行。第一次命令不需要正式擾動快取，也不載入 TensorFlow。第二次可在快取建立後查核已落盤部分，第三次須七組資料完整才會通過。

```sh
P=sem_run/verify/env/bin/python
D=sem_run/verify/download
C=sem_run/fifth/perturb
$P -B evidence/v5/check_views.py "$D"
$P -B evidence/v5/check_views.py "$D" --cache "$C" --digests-only
$P -B evidence/v5/check_views.py "$D" --cache "$C" --require-complete
```

`--digests-only` 會略過裁切迴圈及替身測試，只重建原生視圖並驗快取。也可加上 `--require-complete`。正式快取每組有 18 批，七組共 126 批。僅讀取完成的 NPZ，核對參數來源、檔名、ID、儲存陣列的完整性雜湊、局部值有限性、向量形狀與單位長度，以及 JPEG 重建的 1,449 個原生縮圖雜湊。缺批時顯示 `PARTIAL` 與各組計數，嚴格模式會回傳失敗。暫存合成測試確認可辨認單批 12 張及完整 126 批，能拒絕嚴格模式缺批、雜湊重排、原圖 ID 重排與批次指紋錯誤。重排兩例均重算批次指紋，以驗證順序檢查有獨立作用。

乾淨環境的額外交叉比對可單獨執行。

```sh
sem_run/verify/clean/.venv/bin/python -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "evidence/v5")
import check_views as c
import numpy as np
manifest, dated, ids = c.roster()
expected = c.first_hashes(Path("sem_run/verify/download"), manifest, ids)
with np.load("sem_run/fourth/full-run/v2.npz") as z:
    x = z["detail"]
for start in range(0, len(ids), 12):
    values = [c.sha256(x[i].tobytes()).hexdigest() for i in ids[start:start+12]]
    assert expected["identity", start] == values
print("Matched", len(ids))
PY
```

## 驗收範圍

JPEG 解碼、Lanczos 重採樣和半徑 1.5 的高斯模糊均沿用 Pillow。這裡能檢查輸入、參數與先後順序，沒有驗證函式庫內部數值正確性。正式擾動快取僅保存每張全圖縮圖的像素雜湊，沒有保存其餘 20 個子圖的像素雜湊。替身可驗證資料路徑，無法還原先前神經網路實際接收的每個像素，也無法證明模型準確率或穩定性。原始特徵與分數另見[嵌入驗收](EMBEDDING_CHECK.md)與[局部對比驗收](CONTRAST_CHECK.md)。
