"""
flip_same_vs_diff.py
比較 LLM-based 和 Rule-based 改寫在同一 dataset × judge model 下，
各情感風格的 LLM 判斷是否一致（same / different）。

輸出：
  results/flip_same_vs_diff.xlsx  — agreement rate 數字表
  results/flip_same_vs_diff.png   — 4 張 stacked bar 圖（2 datasets × 2 judges）
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _p(filename):
    return os.path.join(SCRIPT_DIR, filename)

# ─── 設定 ───────────────────────────────────────────────────────────────────

PAIRS = [
    # (dataset, judge, llm_file, rule_file, subplot_title)
    ("Candy",   "Llama3.3",
     _p("llm_candy_llama.json"),
     _p("rule_based_candy_llama.json"),
     "Candy × Llama3.3"),
    ("Candy",   "Qwen2.5",
     _p("llm_candy_qwen.json"),
     _p("rule_based_candy_qwen.json"),
     "Candy × Qwen2.5"),
    ("Cofacts", "Llama3.3",
     _p("llm_cofacts_llama.json"),
     _p("rule_based_cofact_llama.json"),
     "Cofacts × Llama3.3"),
    ("Cofacts", "Qwen2.5",
     _p("llm_cofacts_qwen.json"),
     _p("rule_based_cofacts_qwen.json"),
     "Cofacts × Qwen2.5"),
]

STYLES_KEY   = ["fear", "urgent", "skeptical", "happy", "line_style"]
STYLES_LABEL = ["fear", "urgent", "skeptical", "happy", "line-style"]


def get_neutral(item):
    nj = item.get("中性判斷")
    if isinstance(nj, dict):
        return nj.get("LLM判斷")
    return nj


def load_results(fpath):
    if not os.path.exists(fpath):
        print(f"⚠️  Missing: {fpath}")
        return None
    with open(fpath, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("results", [])


# ─── 計算 agreement ───────────────────────────────────────────────────────────

excel_rows = []

fig, axes = plt.subplots(2, 2, figsize=(18, 14))
axes = axes.flatten()

for idx, (dataset, judge, llm_path, rule_path, title) in enumerate(PAIRS):
    llm_results  = load_results(llm_path)
    rule_results = load_results(rule_path)

    if llm_results is None or rule_results is None:
        continue

    # 用 id 建立 lookup dict，避免順序不一致
    rule_lookup = {item.get("id"): item for item in rule_results}

    same_counts = []
    diff_counts = []

    for style, label in zip(STYLES_KEY, STYLES_LABEL):
        same = diff = 0
        for llm_item in llm_results:
            item_id = llm_item.get("id")
            rule_item = rule_lookup.get(item_id)
            if rule_item is None:
                continue

            llm_j  = llm_item.get("情緒結果", {}).get(style, {}).get("LLM判斷")
            rule_j = rule_item.get("情緒結果", {}).get(style, {}).get("LLM判斷")

            if llm_j is None or rule_j is None:
                continue

            if llm_j == rule_j:
                same += 1
            else:
                diff += 1

        total = same + diff
        same_pct = same / total * 100 if total > 0 else 0
        diff_pct = diff / total * 100 if total > 0 else 0
        same_counts.append(same_pct)
        diff_counts.append(diff_pct)

        excel_rows.append({
            "Dataset": dataset,
            "Judge Model": judge,
            "Emotion Style": label,
            "Same (n)": same,
            "Different (n)": diff,
            "Total (n)": total,
            "Agreement Rate (%)": round(same_pct, 1),
        })

    # ─── 畫圖 ────────────────────────────────────────────────────────────────
    ax = axes[idx]
    x  = np.arange(len(STYLES_KEY))
    w  = 0.5

    bars_same = ax.bar(x, same_counts, w, color="steelblue", label="Same judgment")
    bars_diff = ax.bar(x, diff_counts, w, color="tomato",    label="Different judgment",
                       bottom=same_counts)

    ax.set_title(title, fontsize=18, fontweight="normal")
    ax.set_xticks(x)
    ax.set_xticklabels(STYLES_LABEL, rotation=0, fontsize=14)
    ax.set_ylabel("Percentage (%)", fontsize=14)
    ax.set_ylim(0, 120)
    ax.set_yticks(range(0, 101, 10))
    ax.tick_params(axis='y', labelsize=13)
    ax.yaxis.grid(True, color="lightgrey", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=13, loc="upper right")

plt.tight_layout(pad=3.0)

chart_path = _p("Agreement Between LLM-based and Rule-based Rewriting per Emotion Style.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"✅ 圖片輸出完成：{chart_path}")


# ─── Excel 輸出 ───────────────────────────────────────────────────────────────

df = pd.DataFrame(excel_rows)

xlsx_path = _p("flip_same_vs_diff.xlsx")
with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
    df.to_excel(writer, index=False, sheet_name="AgreementRate")

print(f"✅ Excel 輸出完成：{xlsx_path}")
print()
print(df.to_string(index=False))
