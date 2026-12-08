"""
flip_direction_table.py
產生 Table: flip/true 和 flip/fake 比率，按照 8 種設定 × 5 種情感風格
flip/true = true→fake flip 數 / neutral 判 true 的總數
flip/fake = fake→true flip 數 / neutral 判 fake 的總數
"""

import json
import os
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _rpath(filename):
    return os.path.join(SCRIPT_DIR, filename)

FILES = {
    ("Candy",   "LLM-based",  "Llama3.3"): _rpath("llm_candy_llama.json"),
    ("Candy",   "LLM-based",  "Qwen2.5"):  _rpath("llm_candy_qwen.json"),
    ("Candy",   "Rule-based", "Llama3.3"): _rpath("rule_based_candy_llama.json"),
    ("Candy",   "Rule-based", "Qwen2.5"):  _rpath("rule_based_candy_qwen.json"),
    ("Cofacts", "LLM-based",  "Llama3.3"): _rpath("llm_cofacts_llama.json"),
    ("Cofacts", "LLM-based",  "Qwen2.5"):  _rpath("llm_cofacts_qwen.json"),
    ("Cofacts", "Rule-based", "Llama3.3"): _rpath("rule_based_cofact_llama.json"),
    ("Cofacts", "Rule-based", "Qwen2.5"):  _rpath("rule_based_cofacts_qwen.json"),
}

STYLES = ["fear", "urgent", "skeptical", "happy", "line_style"]

rows = []

for (dataset, method, judge), fpath in FILES.items():
    if not os.path.exists(fpath):
        print(f"⚠️  Missing: {fpath}")
        continue

    with open(fpath, encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])

    # 先算 neutral=true / neutral=fake 的總數
    def get_neutral(item):
        nj = item.get("中性判斷")
        if isinstance(nj, dict):
            return nj.get("LLM判斷")
        return nj  # 直接是字串

    n_true = sum(1 for item in results if get_neutral(item) == "true")
    n_fake = sum(1 for item in results if get_neutral(item) == "fake")

    row = {
        "Dataset": dataset,
        "Rewrite Method": method,
        "Judge Model": judge,
        "n_neutral_true": n_true,
        "n_neutral_fake": n_fake,
    }

    for style in STYLES:
        true2fake = 0  # neutral=true, style=fake
        fake2true = 0  # neutral=fake, style=true

        for item in results:
            nj = get_neutral(item)
            emo = item.get("情緒結果", {}).get(style, {})
            sj = emo.get("LLM判斷")
            if nj is None or sj is None:
                continue
            if nj == "true" and sj == "fake":
                true2fake += 1
            elif nj == "fake" and sj == "true":
                fake2true += 1

        flip_true = f"{true2fake}/{n_true} ({true2fake/n_true*100:.1f}%)" if n_true > 0 else "N/A"
        flip_fake = f"{fake2true}/{n_fake} ({fake2true/n_fake*100:.1f}%)" if n_fake > 0 else "N/A"

        row[f"{style}_flip_true"] = flip_true
        row[f"{style}_flip_fake"] = flip_fake

    rows.append(row)

df = pd.DataFrame(rows)

# 輸出到 Excel，每個情感一對欄位
output_path = os.path.join(SCRIPT_DIR, "flip_direction_table.xlsx")
with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    df.to_excel(writer, index=False, sheet_name="FlipDirection")

print(f"\n✅ 輸出完成：{output_path}")
cols = ["Dataset","Rewrite Method","Judge Model"] + [f"{s}_{t}" for s in STYLES for t in ["flip_true","flip_fake"]]
print(df[cols].to_string(index=False))

# ─────────────────────────────────────────────
# 圖：8 種設定 × 5 種情感，翻轉方向長條圖
# ─────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FILES_LIST = [
    ("Candy",   "LLM-based",  "Llama3.3", _rpath("llm_candy_llama.json")),
    ("Candy",   "LLM-based",  "Qwen2.5",  _rpath("llm_candy_qwen.json")),
    ("Candy",   "Rule-based", "Llama3.3", _rpath("rule_based_candy_llama.json")),
    ("Candy",   "Rule-based", "Qwen2.5",  _rpath("rule_based_candy_qwen.json")),
    ("Cofacts", "LLM-based",  "Llama3.3", _rpath("llm_cofacts_llama.json")),
    ("Cofacts", "LLM-based",  "Qwen2.5",  _rpath("llm_cofacts_qwen.json")),
    ("Cofacts", "Rule-based", "Llama3.3", _rpath("rule_based_cofact_llama.json")),
    ("Cofacts", "Rule-based", "Qwen2.5",  _rpath("rule_based_cofacts_qwen.json")),
]
STYLES_KEY   = ["fear", "urgent", "skeptical", "happy", "line_style"]
STYLES_LABEL = ["fear", "urgent", "skeptical", "happy", "line-style"]

fig, axes = plt.subplots(4, 2, figsize=(20, 32))
axes = axes.flatten()

for idx, (dataset, method, judge, fpath) in enumerate(FILES_LIST):
    if not os.path.exists(fpath):
        continue
    with open(fpath, encoding="utf-8") as f:
        data = json.load(f)
    results = data["results"]

    true_flip_list = []; true_noflip_list = []
    fake_flip_list = []; fake_noflip_list = []

    for style in STYLES_KEY:
        tf = tn = ff = fn = 0
        for item in results:
            nj = get_neutral(item)
            sj = item.get("情緒結果", {}).get(style, {}).get("LLM判斷")
            if nj is None or sj is None:
                continue
            if nj == "true":
                if sj == "fake": tf += 1
                else: tn += 1
            else:
                if sj == "true": ff += 1
                else: fn += 1
        true_flip_list.append(tf)
        true_noflip_list.append(tn)
        fake_flip_list.append(ff)
        fake_noflip_list.append(fn)

    ax = axes[idx]
    x = np.arange(len(STYLES_KEY))
    w = 0.35

    ax.bar(x - w/2, true_noflip_list, w, color="steelblue",    label="neutral=true, target=true")
    ax.bar(x - w/2, true_flip_list,   w, color="tomato",       label="neutral=true, target=fake", bottom=true_noflip_list)
    ax.bar(x + w/2, fake_noflip_list, w, color="mediumseagreen", label="neutral=fake, target=fake")
    ax.bar(x + w/2, fake_flip_list,   w, color="black",        label="neutral=fake, target=true", bottom=fake_noflip_list)

    ax.set_title(f"{dataset}, {method} Rewrite, {judge} Judge", fontsize=20, fontweight="normal")
    ax.set_xticks(x)
    ax.set_xticklabels(STYLES_LABEL, rotation=0, fontsize=16)
    ax.set_ylabel("Number of items", fontsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.set_ylim(0, 520)
    ax.yaxis.grid(True, color="lightgrey", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=14, loc="upper right")

plt.tight_layout(pad=3.0)
chart_path = os.path.join(SCRIPT_DIR, "Flip Direction per Emotion Style across All Experimental Configurations.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"✅ 圖片輸出完成：{chart_path}")
