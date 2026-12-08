import json
import csv
import random
from pathlib import Path
from opencc import OpenCC


INPUT_PATH = Path("candyset_v2.jsonl")

OUTPUT_JSON = Path("candy_claim_label_sample_500.json")
OUTPUT_CSV = Path("candy_claim_label_sample_500.csv")

N_PER_LABEL = 250
RANDOM_SEED = 42

cc = OpenCC("s2twp")  # 簡體轉台灣繁體


def main():
    true_samples = []
    fake_samples = []

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
            except Exception:
                print(f"第 {line_idx} 行 JSON 解析失敗，跳過")
                continue

            claim = str(item.get("claim", "")).strip()
            label = item.get("label", None)

            if not claim or label is None:
                continue

            try:
                label = int(label)
            except Exception:
                continue

            if label not in [0, 1]:
                continue

            claim = cc.convert(claim)

            row = {
                "claim": claim,
                "label": label,
            }

            if label == 0:
                true_samples.append(row)
            elif label == 1:
                fake_samples.append(row)

    print("原始可用 true 數量:", len(true_samples))
    print("原始可用 fake 數量:", len(fake_samples))

    random.seed(RANDOM_SEED)

    sampled_true = random.sample(true_samples, min(N_PER_LABEL, len(true_samples)))
    sampled_fake = random.sample(fake_samples, min(N_PER_LABEL, len(fake_samples)))

    sampled = sampled_true + sampled_fake
    random.shuffle(sampled)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["claim", "label"])
        writer.writeheader()
        writer.writerows(sampled)

    print("\n抽樣完成")
    print("true 抽樣數:", len(sampled_true))
    print("fake 抽樣數:", len(sampled_fake))
    print("total:", len(sampled))
    print("JSON saved:", OUTPUT_JSON.resolve())
    print("CSV saved:", OUTPUT_CSV.resolve())


if __name__ == "__main__":
    main()