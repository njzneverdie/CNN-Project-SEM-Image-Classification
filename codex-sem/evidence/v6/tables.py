"""Build the paired SEM-06 tables from verified CSVs, without fitting or selection."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOCUS = ("texture", "tile_quartile", "all_films", "upper_tail")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(root, out):
    def rows(name):
        return [r for sub in ("results", "tail") for r in read(root / sub / (name + ".csv"))]

    cases = {r["id"]: r for r in read(HERE / "../v5/cases.csv")}
    hard = sorted([i for i, r in cases.items() if int(r["hard"])], key=int)
    summary = rows("summary")
    full = {r["method"]: r for r in summary if r["omitted"] == "none"}
    calls = {(r["method"], r["id"]): int(r["flag"]) for r in rows("decisions")
             if r["omitted"] == "none"}
    if (len(cases), len(hard), len(full), len(summary), len(calls)) != (207, 11, 12, 40, 2484):
        raise ValueError("Incomplete comparison")
    lines = ["# SEM-06｜逐張配對、日期和訓練權重", "",
             "全部方法都在相同 71 張多孔、136 張薄膜上評估。先讀[結論與限制](REPORT.md)。"
             "低段為 FPR 0–5% 的 ROC 面積除以 0.05。上限為回看標籤後允許最多六張誤報且不拆同分的命中數。", ""]

    def table(header, body):
        lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for row in body:
            if len(row) != len(header):
                raise ValueError(row)
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    def rate(r, field):
        return f"{float(r[field]):.2%}"

    lines += ["## 固定判定與排序", "", "增減是相對完整來源的 texture。逐日平均和最差均針對六個薄膜日。", ""]
    table(["方法", "命中", "誤報", "命中增/減", "誤報增/減", "七月 /50", "難例 /11",
           "逐日平均", "最差日", "AUROC", "低段", "上限", "達標"],
          ([m, r["tp"], r["fp"], r["gained"] + "/" + r["lost"], r["new_fp"] + "/" + r["removed_fp"],
            r["july"], r["hard"], rate(r, "day_fpr"), rate(r, "worst_fpr"),
            f'{float(r["auc"]):.4f}', f'{float(r["pauc"]):.4f}', r["ceiling"],
            "是" if int(r["success"]) else "否"] for m, r in full.items()))
    lines += ["## 11 張歷史漏判", "", "欄名為原始清單列號，1 為判成多孔，0 為漏判。", ""]
    table(["方法", *hard], ([m, *(calls[m, i] for i in hard)] for m in full))
    lines += ["## 六個薄膜日與兩個多孔日", "", "各欄為當日判成多孔的張數。薄膜欄是誤報，多孔欄是命中。", ""]
    daily = [r for r in rows("days") if r["omitted"] == "none"]
    dates = sorted({(r["date"], r["label"], r["n"]) for r in daily})
    counts = {(r["method"], r["date"]): r["flagged"] for r in daily}
    table(["方法", *(d + (" 薄膜 /" if l == "films" else " 多孔 /") + n for d, l, n in dates)],
          ([m, *(counts[m, d] for d, _, _ in dates)] for m in full))
    lines += ["## 移除一個薄膜來源日", "", "每格依序是命中、誤報、11 張難例中的命中。保留既有分折。"
              "移除 2013-09-30 會使一折沒有校準樣本。兩個多孔日缺一就不能留整天算正類錨點。", ""]
    reduced = {(r["omitted"], r["method"]): "/".join(r[k] for k in ("tp", "fp", "hard")) for r in summary}
    table(["移除日期", *FOCUS], ([d, *(reduced[d, m] for m in FOCUS)] for d in
                               ["none"] + sorted({d for d, _ in reduced if d != "none"})))
    lines += ["## 原始三折的成對排序訓練", "", "採完整來源且未留出多孔日的方向。初始損失均為 ln(2)。"
              "末步和平均方向的數字各自依該方法的目標計算。權重為平均方向重算的負例比例，四捨五入到百分點後一位。"
              "全部留日與重擬合見 [fits.csv](tail/fits.csv) 及 [weights.csv](tail/weights.csv)。", ""]
    weights = defaultdict(lambda: defaultdict(float))
    for r in read(root / "tail/weights.csv"):
        if r["omitted"] == r["excluded"] == "none" and float(r["weight"]) > 0:
            weights[r["method"], r["cal"]][r["date"]] += float(r["weight"])
    fits = [r for r in read(root / "tail/fits.csv") if r["omitted"] == r["excluded"] == "none"]
    table(["方法", "折", "非零 / 薄膜數", "末步", "平均方向", "各日權重"],
          ([r["method"], r["cal"], r["active"] + "/" + r["n_films"],
            f'{float(r["final"]):.5f}', f'{float(r["averaged"]):.5f}',
            "、".join(f"{d} {w:.1%}" for d, w in sorted(weights[r["method"], r["cal"]].items()))]
           for r in fits))
    with out.open("x") as f:
        f.write("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
