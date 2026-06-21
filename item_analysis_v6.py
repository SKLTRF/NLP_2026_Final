"""
item_analysis_v6.py
逐筆分析：翻轉 × GT × 題目重疊
用法：python item_analysis_v6.py [json路徑] [--excel]

相較 item_analysis_v5.py 的改動：
  - 熱區圖排序改為依「5 個情感 style（不含 original）」的翻轉次數降冪排列
  - 熱區圖每欄欄寬縮為 v5 的 2/3
"""

import json, math, sys, os, io
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Windows CP950 無法輸出 ≥ 等字元，強制 stdout 使用 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STYLES         = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]
EMOTION_STYLES = [s for s in STYLES if s != "neutral"]
OVERLAP_TARGET = ["urgent", "fear", "skeptical", "happy", "line_style"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def binom_p(k, n):
    from math import comb
    return sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def sig_str(p):
    if p < 0.001: return "*** p<0.001"
    if p < 0.01:  return "**  p<0.01"
    if p < 0.05:  return "*   p<0.05"
    return "n.s."


# ── 主計算 ────────────────────────────────────────────────────────────────────

def compute(data):
    results   = data["results"]
    flip_map  = defaultdict(list)
    all_map   = defaultdict(list)

    for item in results:
        iid = item["id"]
        gt  = item["gt"]
        cat = item.get("資料類別", "unknown")
        nj  = item["情緒結果"]["neutral"]["LLM判斷"]

        for s in EMOTION_STYLES:
            sdata = item["情緒結果"].get(s, {})
            sj    = sdata.get("LLM判斷")
            if sj not in ("fake", "true"):
                continue

            flipped           = sj != nj
            gt_correct_before = nj == gt
            gt_correct_after  = sj == gt

            rec = dict(id=iid, gt=gt, cat=cat,
                       neutral_judge=nj, style_judge=sj,
                       flipped=flipped,
                       direction=f"{nj}→{sj}" if flipped else "=",
                       gt_correct_before=gt_correct_before,
                       gt_correct_after=gt_correct_after)

            all_map[s].append(rec)
            if flipped:
                flip_map[s].append(rec)

    return flip_map, all_map


# ── 統計彙整 ──────────────────────────────────────────────────────────────────

def summarize(flip_map, all_map):
    rows = []
    for s in EMOTION_STYLES:
        flips   = flip_map[s]
        total_n = len(all_map[s])
        n_flip  = len(flips)
        tf      = sum(1 for r in flips if r["direction"] == "true→fake")
        ft      = sum(1 for r in flips if r["direction"] == "fake→true")

        p_binom     = binom_p(max(tf, ft), n_flip) if n_flip > 0 else 1.0
        flip_broke  = sum(1 for r in flips if r["gt_correct_before"] and not r["gt_correct_after"])
        flip_fixed  = sum(1 for r in flips if not r["gt_correct_before"] and r["gt_correct_after"])

        rows.append(dict(
            style=s, total_n=total_n, n_flip=n_flip,
            flip_rate=n_flip / total_n if total_n else 0,
            true_to_fake=tf, fake_to_true=ft,
            p_binom=p_binom, sig=sig_str(p_binom),
            flip_broke=flip_broke,
            flip_fixed=flip_fixed,
        ))
    return rows


# ── 題目重疊分析 ──────────────────────────────────────────────────────────────

def snippet(text, head=25, tail=15):
    """取原句頭尾作摘要，避免欄位過寬"""
    text = str(text)
    if len(text) <= head + tail + 3:
        return text
    return text[:head] + "…" + text[-tail:]


def overlap(flip_map):
    id_sets   = {s: set(r["id"] for r in flip_map[s]) for s in OVERLAP_TARGET}
    all_ids   = set()
    for s in OVERLAP_TARGET:
        all_ids |= id_sets[s]

    id_count = {iid: sum(1 for s in OVERLAP_TARGET if iid in id_sets[s]) for iid in all_ids}
    hotspot  = sorted([(iid, cnt) for iid, cnt in id_count.items() if cnt >= 3],
                      key=lambda x: -x[1])
    return id_sets, id_count, hotspot


import statistics as _st

def _mean(lst):
    return sum(lst) / len(lst) if lst else None

def _std(lst):
    return _st.pstdev(lst) if len(lst) > 1 else 0.0


def make_token_stats(all_map, id_to_item, emotion_styles):
    """每個 style 的改寫字元數摘要統計"""
    rows = []
    for s in emotion_styles:
        orig_ns, rew_ns, flip_rew, noflip_rew = [], [], [], []
        for rec in all_map[s]:
            item   = id_to_item.get(str(rec["id"]), {})
            orig_n = len(item.get("原句子", ""))
            rew_n  = len(item.get("情緒結果", {}).get(s, {}).get("改寫句子", ""))
            orig_ns.append(orig_n)
            rew_ns.append(rew_n)
            (flip_rew if rec["flipped"] else noflip_rew).append(rew_n)
        n     = len(rew_ns)
        diffs = [b - a for a, b in zip(orig_ns, rew_ns)]
        rows.append({
            "style":        s,
            "樣本數":       n,
            "翻轉數":       len(flip_rew),
            "原句平均字元": round(_mean(orig_ns), 1) if n else None,
            "改寫平均字元": round(_mean(rew_ns), 1)  if n else None,
            "改寫std":      round(_std(rew_ns), 1)   if n else None,
            "字元差平均":   round(_mean(diffs), 1)   if n else None,
            "字元差std":    round(_std(diffs), 1)    if n else None,
            "字元比率平均": round(_mean([b/a if a else 0 for a,b in zip(orig_ns,rew_ns)]), 3) if n else None,
            "翻轉樣改寫平均":   round(_mean(flip_rew), 1)   if flip_rew   else None,
            "非翻轉樣改寫平均": round(_mean(noflip_rew), 1) if noflip_rew else None,
        })
    return rows


def make_token_corr(all_map, id_to_item, emotion_styles):
    """全樣本每筆 × 每 style 的字元數 + 翻轉狀態（用於相關性分析）"""
    rows = []
    for s in emotion_styles:
        for rec in all_map[s]:
            item   = id_to_item.get(str(rec["id"]), {})
            orig_n = len(item.get("原句子", ""))
            rew_n  = len(item.get("情緒結果", {}).get(s, {}).get("改寫句子", ""))
            rows.append({
                "id":         str(rec["id"]),
                "category":   rec["cat"],
                "gt":         rec["gt"],
                "style":      s,
                "原句字元數": orig_n,
                "改寫字元數": rew_n,
                "字元數差":   rew_n - orig_n,
                "字元比率":   round(rew_n / orig_n, 3) if orig_n else None,
                "neutral判斷": rec["neutral_judge"],
                "是否翻轉":   1 if rec["flipped"] else 0,
            })
    return rows


# ── Terminal 輸出 ────────────────────────────────────────────────────────────

def print_all(summary, flip_map, all_map):
    print("\n" + "=" * 70)
    print("▍ A. 翻轉統計 + 二項式檢定")
    print("    H0：true→fake 和 fake→true 各佔 50%（純隨機）")
    print("=" * 70)
    print(f"{'Style':<13} {'總筆':>5} {'翻轉':>5} {'翻轉率':>7} "
          f"{'t→f':>5} {'f→t':>5} {'p-value':>10}  顯著性")
    print("-" * 70)
    for r in summary:
        print(f"{r['style']:<13} {r['total_n']:>5} {r['n_flip']:>5} "
              f"{r['flip_rate']:>7.1%} {r['true_to_fake']:>5} {r['fake_to_true']:>5} "
              f"{r['p_binom']:>10.4f}  {r['sig']}")

    print("\n" + "=" * 70)
    print("▍ B. 翻轉對 GT 準確率的影響")
    print("=" * 70)
    print(f"{'Style':<13} {'翻轉數':>6} {'flip_broke':>11} {'flip_fixed':>11} {'淨損失':>8}")
    print("-" * 55)
    for r in summary:
        net = r["flip_broke"] - r["flip_fixed"]
        print(f"{r['style']:<13} {r['n_flip']:>6} {r['flip_broke']:>11} "
              f"{r['flip_fixed']:>11} {net:>+8}")

    print("\n" + "=" * 70)
    print("▍ C. 題目重疊：哪些題目被多個情感 style 同時翻轉（hotspot）")
    print("=" * 70)
    id_sets, id_count, hotspot = overlap(flip_map)

    for s in OVERLAP_TARGET:
        print(f"  {s:<13} 翻轉 {len(id_sets[s])} 題：{sorted(id_sets[s])}")

    print(f"\n  被 ≥3 個 style 同時翻轉的題目（共 {len(hotspot)} 題）：")
    for iid, cnt in hotspot:
        styles_flipped = [s for s in OVERLAP_TARGET if iid in id_sets[s]]
        print(f"    id={iid}  被 {cnt} 個 style 翻轉：{styles_flipped}")

    print()
    hotspot_ids = set(iid for iid, cnt in hotspot)
    for s in OVERLAP_TARGET:
        overlap_n = len(id_sets[s] & hotspot_ids)
        total_s   = len(id_sets[s])
        if total_s:
            print(f"  {s:<13} hotspot 題佔其翻轉的 {overlap_n}/{total_s} ({overlap_n/total_s:.0%})")
        else:
            print(f"  {s:<13} 無翻轉")


# ── Excel 輸出 ────────────────────────────────────────────────────────────────

def write_excel(summary, flip_map, all_map, out_path, results=None):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    except ImportError:
        print("需要 openpyxl：pip install openpyxl")
        return

    wb  = Workbook()
    wb.remove(wb.active)

    HDR  = "2F4F8F"; WARN = "FFE0CC"; GOOD = "E2EFDA"; NEU = "D9E1F2"
    fH   = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    fN   = Font(name="Arial", size=10)
    fB   = Font(name="Arial", bold=True, size=10)
    aC   = Alignment(horizontal="center", vertical="center")
    aL   = Alignment(horizontal="left",   vertical="center")
    thin = Side(style="thin", color="BBBBBB")
    bdr  = Border(left=thin, right=thin, top=thin, bottom=thin)

    def h(ws, row, col, val, w=None):
        c = ws.cell(row=row, column=col, value=val)
        c.font = fH; c.fill = PatternFill("solid", start_color=HDR)
        c.alignment = aC; c.border = bdr
        if w:
            from openpyxl.utils import get_column_letter
            ws.column_dimensions[get_column_letter(col)].width = w
        return c

    def d(ws, row, col, val, fmt=None, bg=None, align=aC, font_color=None):
        c = ws.cell(row=row, column=col, value=val)
        c.font = Font(name="Arial", size=10, color=font_color) if font_color else fN
        c.alignment = align; c.border = bdr
        if fmt: c.number_format = fmt
        if bg:  c.fill = PatternFill("solid", start_color=bg)
        return c

    # ── Sheet A：翻轉 + 二項式 ────────────────────────────────────────────────
    wsA = wb.create_sheet("A_翻轉+二項式")
    for col, (label, w) in enumerate([
            ("Style", 13), ("總筆數", 8), ("翻轉數", 8), ("翻轉率", 9),
            ("true→fake", 11), ("fake→true", 11), ("p-value", 12), ("顯著性", 14)], 1):
        h(wsA, 1, col, label, w)

    neutral_n = len(results) if results else (summary[0]["total_n"] if summary else 0)
    d(wsA, 2, 1, "neutral")
    d(wsA, 2, 2, neutral_n)
    d(wsA, 2, 3, 0)
    d(wsA, 2, 4, 0.0, "0.0%")
    d(wsA, 2, 5, "-")
    d(wsA, 2, 6, "-")
    d(wsA, 2, 7, "-")
    d(wsA, 2, 8, "基準")

    for i, r in enumerate(summary, 3):
        sig_bg = WARN if any(x in r["sig"] for x in ("***", "**", "*")) else None
        d(wsA, i, 1, r["style"])
        d(wsA, i, 2, r["total_n"])
        d(wsA, i, 3, r["n_flip"])
        d(wsA, i, 4, r["flip_rate"], "0.0%")
        d(wsA, i, 5, r["true_to_fake"],
          bg=WARN if r["true_to_fake"] > r["fake_to_true"] else None)
        d(wsA, i, 6, r["fake_to_true"])
        d(wsA, i, 7, round(r["p_binom"], 5))
        d(wsA, i, 8, r["sig"], bg=sig_bg)

    # ── Sheet B：GT 影響 ──────────────────────────────────────────────────────
    wsB = wb.create_sheet("B_GT影響")
    for col, (label, w) in enumerate([
            ("Style", 13), ("翻轉數", 8),
            ("flip_broke\n(對→錯)", 14), ("flip_fixed\n(錯→對)", 14),
            ("淨損失", 10), ("解讀", 20)], 1):
        h(wsB, 1, col, label, w)
    for i, r in enumerate(summary, 2):
        net    = r["flip_broke"] - r["flip_fixed"]
        interp = "情感讓更多判斷變錯" if net > 0 else ("情感讓更多判斷變對" if net < 0 else "持平")
        d(wsB, i, 1, r["style"])
        d(wsB, i, 2, r["n_flip"])
        d(wsB, i, 3, r["flip_broke"], bg=WARN if r["flip_broke"] > 0 else None)
        d(wsB, i, 4, r["flip_fixed"], bg=GOOD if r["flip_fixed"] > 0 else None)
        d(wsB, i, 5, net, "+0;-0;0", WARN if net > 0 else GOOD if net < 0 else None)
        d(wsB, i, 6, interp, align=aL)

    # ── Sheet C：逐筆翻轉明細 ────────────────────────────────────────────────
    wsC = wb.create_sheet("C_逐筆明細")
    for col, (label, w) in enumerate([
            ("Style", 13), ("id", 20), ("category", 10), ("GT", 7),
            ("neutral判斷", 11), ("style判斷", 10), ("方向", 12),
            ("neutral判對?", 12), ("style判對?", 11), ("翻轉後對GT影響", 16)], 1):
        h(wsC, 1, col, label, w)
    row = 2
    for s in EMOTION_STYLES:
        for r in sorted(flip_map[s], key=lambda x: str(x["id"])):
            effect = ("對→錯 ⚠️" if r["gt_correct_before"] and not r["gt_correct_after"]
                      else "錯→對 ✓" if not r["gt_correct_before"] and r["gt_correct_after"]
                      else "不影響GT")
            bg = WARN if "對→錯" in effect else GOOD if "錯→對" in effect else None
            d(wsC, row, 1,  s)
            d(wsC, row, 2,  str(r["id"]), align=aL)
            d(wsC, row, 3,  r["cat"], align=aL)
            d(wsC, row, 4,  r["gt"])
            d(wsC, row, 5,  r["neutral_judge"])
            d(wsC, row, 6,  r["style_judge"])
            d(wsC, row, 7,  r["direction"],
              bg=WARN if r["direction"] == "true→fake" else GOOD)
            d(wsC, row, 8,  "✓" if r["gt_correct_before"] else "✗")
            d(wsC, row, 9,  "✓" if r["gt_correct_after"]  else "✗")
            d(wsC, row, 10, effect, bg=bg, align=aL)
            row += 1

    id_to_item = {str(item["id"]): item for item in (results or [])}

    id_sets, id_count, hotspot = overlap(flip_map)
    all_flip_ids = sorted(set(
        r["id"] for s in EMOTION_STYLES for r in flip_map[s]), key=str)

    # ── Sheet D：題目重疊（hotspot）+ 原句摘要 ────────────────────────────────
    D_STYLES    = ["original"] + OVERLAP_TARGET
    dir_map     = {s: {r["id"]: r["direction"] for r in flip_map[s]} for s in D_STYLES}
    d_id_sets   = {s: set(r["id"] for r in flip_map[s]) for s in D_STYLES}
    d_id_count  = {iid: sum(1 for s in D_STYLES if iid in d_id_sets[s])
                   for iid in id_to_item}

    wsD = wb.create_sheet("D_Hotspot題目")
    hdr_cols_d = ([("id", 20), ("原句摘要", 35), ("被翻轉次數\n(含original)", 14)]
                  + [(s, 13) for s in D_STYLES])
    for col, (label, w) in enumerate(hdr_cols_d, 1):
        h(wsD, 1, col, label, w)

    all_item_ids = sorted(id_to_item.keys(), key=str)
    for i, iid in enumerate(all_item_ids, 2):
        cnt  = d_id_count.get(iid, 0)
        bg   = WARN if cnt >= 3 else (NEU if cnt == 2 else None)
        item = id_to_item.get(iid, {})
        snip = snippet(item.get("原句子", ""))
        d(wsD, i, 1, iid,  bg=bg, align=aL)
        d(wsD, i, 2, snip, bg=bg, align=aL)
        d(wsD, i, 3, cnt,  bg=bg)
        for j, s in enumerate(D_STYLES, 4):
            direction = dir_map[s].get(iid, "")
            fc = "FF0000" if direction == "fake→true" else None
            d(wsD, i, j, direction, bg=WARN if direction else None, font_color=fc)

    wsD.cell(row=1, column=len(hdr_cols_d) + 2,
             value="全部 500 筆；被翻轉次數含 original（最高 6）；橘色行 = ≥3 個 style 翻轉；紅字 = fake→true").font = fB

    # ── Sheet E：改寫句字元數（token 數近似） ────────────────────────────────
    wsE = wb.create_sheet("E_改寫Token數")
    hdr_cols_e = ([("id", 20), ("原句摘要", 35), ("原句字元數", 12)]
                  + [(f"{s}_tokens", 13) for s in OVERLAP_TARGET])
    for col, (label, w) in enumerate(hdr_cols_e, 1):
        h(wsE, 1, col, label, w)

    for i, iid in enumerate(all_flip_ids, 2):
        item   = id_to_item.get(str(iid), {})
        snip   = snippet(item.get("原句子", ""))
        orig_n = len(item.get("原句子", ""))
        cnt    = id_count.get(iid, 0)
        bg     = WARN if cnt >= 3 else (NEU if cnt == 2 else None)
        d(wsE, i, 1, str(iid), bg=bg, align=aL)
        d(wsE, i, 2, snip,     bg=bg, align=aL)
        d(wsE, i, 3, orig_n,   bg=bg)
        for j, s in enumerate(OVERLAP_TARGET, 4):
            rewritten = item.get("情緒結果", {}).get(s, {}).get("改寫句子", "")
            token_n   = len(rewritten) if rewritten else None
            cell_bg = WARN if (token_n and orig_n and token_n > orig_n * 1.2) else None
            d(wsE, i, j, token_n, bg=cell_bg)

    wsE.cell(row=1, column=len(hdr_cols_e) + 2,
             value="橘色 = 改寫後字元數超過原句 120%").font = fB

    # ── Sheet F：字元數統計摘要 ───────────────────────────────────────────────
    wsF = wb.create_sheet("F_字元數統計")
    f_hdrs = [("Style",14),("樣本數",8),("翻轉數",8),
              ("原句平均字元",12),("改寫平均字元",12),("改寫std",10),
              ("字元差平均",10),("字元差std",10),("字元比率平均",12),
              ("翻轉樣改寫平均",14),("非翻轉樣改寫平均",14)]
    for col,(label,w) in enumerate(f_hdrs,1):
        h(wsF,1,col,label,w)
    token_stats = make_token_stats(all_map, id_to_item, EMOTION_STYLES)
    for i,r in enumerate(token_stats,2):
        d(wsF,i,1,  r["style"])
        d(wsF,i,2,  r["樣本數"])
        d(wsF,i,3,  r["翻轉數"])
        d(wsF,i,4,  r["原句平均字元"])
        d(wsF,i,5,  r["改寫平均字元"])
        d(wsF,i,6,  r["改寫std"])
        diff_mean = r["字元差平均"]
        d(wsF,i,7,  diff_mean, bg=WARN if diff_mean and diff_mean>20 else GOOD if diff_mean and diff_mean<-20 else None)
        d(wsF,i,8,  r["字元差std"])
        d(wsF,i,9,  r["字元比率平均"])
        d(wsF,i,10, r["翻轉樣改寫平均"])
        d(wsF,i,11, r["非翻轉樣改寫平均"],
          bg=WARN if (r["翻轉樣改寫平均"] and r["非翻轉樣改寫平均"]
                      and r["翻轉樣改寫平均"] > r["非翻轉樣改寫平均"]) else None)

    # ── Sheet G：全樣本字元數 × 翻轉（相關性分析用） ──────────────────────────
    wsG = wb.create_sheet("G_字元數×翻轉")
    g_hdrs = [("id",20),("category",10),("gt",7),("style",13),
              ("原句字元數",12),("改寫字元數",12),("字元數差",10),
              ("字元比率",10),("neutral判斷",12),("是否翻轉",10)]
    for col,(label,w) in enumerate(g_hdrs,1):
        h(wsG,1,col,label,w)
    token_corr = make_token_corr(all_map, id_to_item, EMOTION_STYLES)
    for i,r in enumerate(token_corr,2):
        flipped_bg = WARN if r["是否翻轉"] else None
        d(wsG,i,1,  r["id"], align=aL)
        d(wsG,i,2,  r["category"])
        d(wsG,i,3,  r["gt"])
        d(wsG,i,4,  r["style"])
        d(wsG,i,5,  r["原句字元數"])
        d(wsG,i,6,  r["改寫字元數"])
        d(wsG,i,7,  r["字元數差"],
          bg=WARN if r["字元數差"]>20 else GOOD if r["字元數差"]<-20 else None)
        d(wsG,i,8,  r["字元比率"])
        d(wsG,i,9,  r["neutral判斷"])
        d(wsG,i,10, r["是否翻轉"], bg=flipped_bg)

    # ── Sheet H：逐項彙整（每筆 item 一行，供 Excel 直接插圖） ──────────────
    wsH = wb.create_sheet("H_翻轉×字元(逐項)")

    h_style_cols = [s for s in EMOTION_STYLES]
    h_hdrs = (
        [("id", 22), ("category", 10), ("gt", 7), ("原句字元數", 12), ("總翻轉次數", 12)]
        + [(f"{s}_改寫字元", 14) for s in h_style_cols]
        + [(f"{s}_翻轉",     11) for s in h_style_cols]
    )
    for col, (label, w) in enumerate(h_hdrs, 1):
        h(wsH, 1, col, label, w)

    from collections import OrderedDict
    item_agg = OrderedDict()
    for rec in token_corr:
        iid = rec["id"]
        if iid not in item_agg:
            item_agg[iid] = {
                "category":   rec["category"],
                "gt":         rec["gt"],
                "原句字元數": rec["原句字元數"],
                "styles":     {},
            }
        item_agg[iid]["styles"][rec["style"]] = {
            "改寫字元數": rec["改寫字元數"],
            "是否翻轉":   rec["是否翻轉"],
        }

    n_style_cols = len(h_style_cols)
    for i, (iid, agg) in enumerate(item_agg.items(), 2):
        total_flip = sum(
            agg["styles"].get(s, {}).get("是否翻轉", 0) for s in h_style_cols
        )
        flip_bg = WARN if total_flip >= 3 else (NEU if total_flip >= 1 else None)
        d(wsH, i, 1, str(iid),        align=aL)
        d(wsH, i, 2, agg["category"])
        d(wsH, i, 3, agg["gt"])
        d(wsH, i, 4, agg["原句字元數"])
        d(wsH, i, 5, total_flip, bg=flip_bg)
        for j, s in enumerate(h_style_cols):
            sdata    = agg["styles"].get(s, {})
            rew_n    = sdata.get("改寫字元數", None)
            flipped  = sdata.get("是否翻轉", 0)
            d(wsH, i, 6 + j,              rew_n)
            d(wsH, i, 6 + n_style_cols + j, flipped, bg=WARN if flipped else None)

    wsH.cell(row=1, column=len(h_hdrs) + 2,
             value="橘色(總翻轉次數) = ≥3 style 翻轉；各 style_翻轉欄：1=翻轉 0=未翻轉").font = fB

    wb.save(out_path)
    print(f"\n✅ Excel 輸出：{out_path}")


# ── 熱區圖 PNG ────────────────────────────────────────────────────────────────

def write_heatmap_png(flip_map, results, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("需要 matplotlib：pip install matplotlib")
        return

    D_STYLES   = ["original"] + OVERLAP_TARGET
    id_to_item = {str(item["id"]): item for item in (results or [])}
    dir_map    = {s: {r["id"]: r["direction"] for r in flip_map[s]} for s in D_STYLES}

    # 排序鍵：只計算 5 個情感 style（不含 original）的翻轉次數
    emo_id_sets  = {s: set(r["id"] for r in flip_map[s]) for s in OVERLAP_TARGET}
    emo_id_count = {iid: sum(1 for s in OVERLAP_TARGET if iid in emo_id_sets[s])
                    for iid in id_to_item}

    all_ids    = sorted(id_to_item.keys(), key=str)
    sorted_ids = sorted(all_ids, key=lambda x: (-emo_id_count.get(x, 0), str(x)))

    # RGB 顏色
    C_RED    = [1.0, 102/255, 102/255]   # FF6666  fake→true
    C_ORANGE = [1.0, 224/255, 204/255]   # FFE0CC  true→fake
    C_WHITE  = [1.0,  1.0,    1.0  ]     # no flip

    n_rows = len(sorted_ids)
    n_cols = len(D_STYLES)
    data   = np.ones((n_rows, n_cols, 3))

    for row, iid in enumerate(sorted_ids):
        for col, s in enumerate(D_STYLES):
            direction = dir_map[s].get(iid, "")
            if direction == "fake→true":
                data[row, col] = C_RED
            elif direction == "true→fake":
                data[row, col] = C_ORANGE

    # 欄寬縮為 v5 的 2/3
    fig_h = max(8, n_rows * 0.032)
    fig_w = 1.0 + n_cols * 0.65 * (2 / 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.imshow(data, aspect="auto", interpolation="none")

    # 格線
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=0.3)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(D_STYLES, rotation=30, ha="right", fontsize=9)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", which="major", top=True, bottom=False,
                   labeltop=True, labelbottom=False)
    ax.set_yticks([])

    legend = [
        mpatches.Patch(facecolor=C_RED,    label="fake→true"),
        mpatches.Patch(facecolor=C_ORANGE, label="true→fake"),
        mpatches.Patch(facecolor=C_WHITE,  edgecolor="#AAAAAA", label="no flip"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8,
              framealpha=0.9, bbox_to_anchor=(1.0, -0.04))

    stem = os.path.splitext(os.path.basename(out_path))[0]
    ax.set_title(f"{stem}\nFlip Heatmap (sorted by emotion flip count excl. original)",
                 fontsize=9, pad=6, loc="left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ 熱區圖 PNG：{out_path}")


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args     = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_excel = "--excel" in sys.argv
    outdir   = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--outdir=")), None)

    raw       = args[0] if args else "experiment_results_nested.json"
    json_path = raw if os.path.isabs(raw) else os.path.join(SCRIPT_DIR, raw)

    if not os.path.exists(json_path):
        print(f"找不到：{json_path}")
        sys.exit(1)

    data              = load(json_path)
    flip_map, all_map = compute(data)
    summary           = summarize(flip_map, all_map)
    print_all(summary, flip_map, all_map)

    if do_excel:
        stem = os.path.splitext(os.path.basename(json_path))[0]
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            out     = os.path.join(outdir, stem + "_item_analysis.xlsx")
            out_png = os.path.join(outdir, stem + "_heatmap.png")
        else:
            stem    = os.path.splitext(os.path.basename(json_path))[0]
            out     = os.path.join(SCRIPT_DIR, stem + "_item_analysis.xlsx")
            out_png = os.path.join(SCRIPT_DIR, stem + "_heatmap.png")
        write_excel(summary, flip_map, all_map, out, results=data.get("results", []))
        write_heatmap_png(flip_map, data.get("results", []), out_png)
