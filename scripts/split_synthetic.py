import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
TRAIN_RATIO = 0.85
INPUT_PATH = Path("data/processed/synthetic_filtered.jsonl")
OUT_TRAIN = Path("data/processed/synthetic_train.jsonl")
OUT_VAL = Path("data/processed/synthetic_val.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    items = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line.strip()))
    return items


def main():
    random.seed(SEED)
    raw_data = load_jsonl(INPUT_PATH)
    if not raw_data:
        print(f"❌ ไม่พบข้อมูลใน {INPUT_PATH}")
        return

    print(f"📂 โหลดข้อมูลจาก {INPUT_PATH}: ทั้งหมด {len(raw_data)} ข้อ")

    # 1. จัดกลุ่มตาม behavior_type (grounded vs refusal)
    by_behavior = defaultdict(list)
    for row in raw_data:
        b_type = row.get("metadata", {}).get("behavior_type", "unknown")
        by_behavior[b_type].append(row)

    train_set = []
    val_set = []

    print("\n📊 การแบ่งสัดส่วน Stratified 85/15:")
    for b_type, group in by_behavior.items():
        random.shuffle(group)
        split_idx = int(len(group) * TRAIN_RATIO)
        train_group = group[:split_idx]
        val_group = group[split_idx:]

        train_set.extend(train_group)
        val_set.extend(val_group)
        print(
            f"- {b_type:<10}: รวม {len(group):>3} ข้อ | Train:"
            f" {len(train_group):>3} ข้อ | Val: {len(val_group):>3} ข้อ"
        )

    # 2. สับเปลี่ยนลำดับข้อมูลเพื่อไม่ให้เรียงตาม class
    random.shuffle(train_set)
    random.shuffle(val_set)

    # 3. บันทึกผลลัพธ์
    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for row in train_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(OUT_VAL, "w", encoding="utf-8") as f:
        for row in val_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n✅ บันทึกสำเร็จ:")
    print(f"- {OUT_TRAIN}: {len(train_set)} ข้อ")
    print(f"- {OUT_VAL}: {len(val_set)} ข้อ")


if __name__ == "__main__":
    main()
