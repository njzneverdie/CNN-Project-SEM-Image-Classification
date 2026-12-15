"""Create the Markdown paired analysis from stress decisions and measured pixels."""
import csv
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
NAMES = {"identity":"原圖", "minus20":"−20", "plus20":"+20", "gamma08":"γ 0.8",
         "gamma125":"γ 1.25", "blur":"模糊", "rotate180":"旋轉 180°"}
ARMS = [("texture","rank"), ("local","rank"), ("texture","anchor"), ("pyramid","anchor")]


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent rows")


def span(seq):
    return f"{median(seq):.2%} ({min(seq):.2%}–{max(seq):.2%})"


def build(folder, pixels, output):
    meta = {r["id"]:r for r in read(HERE/"cases.csv")}
    hard = {i for i,r in meta.items() if r["hard"]=="1"}
    pos = {i for i,r in meta.items() if r["label"]=="porous"}
    neg = set(meta)-pos
    require(len(pos)==71 and len(neg)==136 and len(hard)==11)
    px = {(r["id"],r["condition"]):r for r in read(pixels)}
    ops = list(NAMES)
    require(len(px)==1449)
    calls = {}
    for r in read(folder/"decisions.csv"):
        i, op, m, rule = (r[k] for k in ("id","condition","method","rule"))
        require(r["pixel_digest"]==px[i,op]["pixel_digest"])
        require(r["original"]==meta[i][m+"_"+rule] and r["flag"] in ("1","0"))
        require((i,op,m,rule) not in calls)
        calls[i,op,m,rule] = int(r["flag"])
    require(len(calls)==5796)
    summary = {(r["method"],r["rule"],r["condition"]):r for r in read(folder/"summary.csv")}
    require(len(summary)==28)
    lines = ["# 七種條件下的逐圖判定", "",
             "依[配對分析規則](STRESS_REPORT_PLAN.md)整理。每個條件仍為同一批 207 張。"
             "正負號分別表示相對未改動影像新增和失去的標記。最後一欄僅對照原先的 40 張命中和至多 6 張誤報，不能據此選前處理。",
             "", "[逐張旗標](stability/stability.csv) · [每日翻轉數與分母](stability/days.csv) · [像素變化](pixels.csv)", "",
             "## 改了多少像素", "",
             "每列為 207 張查詢的中位數和範圍。每張圖有 523,776 個輸入像素。截斷只計算加減後嚴格超出 0 至 255 的值。旋轉的改變比例反映方向，不量測噪音。", "",
             "| 變換 | 值改變的像素比例 | 截斷比例 | 平均絕對灰階差的中位數 |",
             "|---|---:|---:|---:|"]
    for op in ops:
        p = [px[i,op] for i in meta]
        require(all(int(x["n"])==1023*512 for x in p))
        changed = span([int(x["changed"])/int(x["n"]) for x in p])
        clip = span([int(x["clipped"])/int(x["n"]) for x in p]) if op in ("minus20","plus20") else "—"
        mae = median(float(x["mean_absolute_change"]) for x in p)
        lines.append(f"| {NAMES[op]} | {changed} | {clip} | {mae:.2f} |")
    for m,rule in ARMS:
        lines += ["",f"## {m} / {rule}", "",
                  "| 條件 | 命中 /71 | 命中增減 | 誤報 /136 | 誤報增減 | 翻轉 /207 | 命中 /11 | 最差薄膜日 | 兩項皆達標 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        sets = [{i for i in meta if calls[i,op,m,rule]} for op in ops]
        baseline = sets[0]
        require(baseline=={i for i in meta if int(meta[i][m+"_"+rule])})
        for op,hit in zip(ops,sets):
            a,b = hit-baseline,baseline-hit
            tp,fp = len(hit&pos),len(hit&neg)
            gained,lost,extra,removed = len(a&pos),len(b&pos),len(a&neg),len(b&neg)
            flips = len(a|b)
            h = len(hit&hard)
            row = summary[m,rule,op]
            require([tp,fp,h,gained,lost,extra,removed,flips]==[int(row[k]) for k in
                    ("tp","fp","hard","gained","lost","new_fp","removed_fp","flips")])
            days = [{i for i in neg if meta[i]["date"]==d} for d in {meta[i]["date"] for i in neg}]
            worst = max(len(day&hit)/len(day) for day in days)
            require(worst==float(row["worst_fpr"]))
            goal = "是" if tp>=40 and fp<=6 else "否"
            lines.append(f"| {NAMES[op]} | {tp} | +{gained} / −{lost} | {fp} | +{extra} / −{removed} | {flips} | {h} | {worst:.2%} | {goal} |")
        flagged,ever = set.intersection(*sets),set.union(*sets)
        variable = ever-flagged
        lines += ["", f"至少一次翻轉的原圖共 {len(variable)}/207。原 11 張是多孔影像的子集。", "",
                  "| 類別 | 全部標記 | 從未標記 | 曾翻轉 |", "|---|---:|---:|---:|"]
        for name,group in (("多孔",pos),("薄膜",neg),("原 11 張",hard)):
            lines.append(f"| {name} | {len(group&flagged)} | {len(group-ever)} | {len(group&variable)} |")
        lines += ["", "| 清單列 | "+" | ".join(NAMES.values())+" |", "|---:"+"|---:"*7+"|"]
        for i in sorted(hard,key=int):
            lines.append(f"| {i} | "+" | ".join(str(calls[i,o,m,rule]) for o in ops)+" |")
    with output.open("x") as fp:
        fp.write("\n".join(lines)+"\n")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
