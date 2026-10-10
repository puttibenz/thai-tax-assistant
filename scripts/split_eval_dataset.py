from collections import defaultdict
import json
from pathlib import Path
import random

SEED = 42
DEV_RATIO = 0.65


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

    # 1. โหลดข้อมูลภาษีจาก candidates_tax.jsonl
    tax_cases = load_jsonl(Path("data/eval/candidates_tax.jsonl"))

    # 2. รวม 40 ข้อ OOS & Adversarial (ถ้าคุณบันทึกไว้ใน candidates_oos_adv.jsonl หรือ dev_v0.jsonl)
    oos_adv_path = Path("data/eval/candidates_oos_adv.jsonl")
    oos_adv_cases = (
        load_jsonl(oos_adv_path)
        if oos_adv_path.exists()
        else load_jsonl(Path("data/eval/dev_v0.jsonl"))
    )

    all_raw = tax_cases + oos_adv_cases

    # 3. Deduplicate ตามคำถาม (ป้องกันข้อซ้ำ)
    unique_cases = []
    seen_questions = set()
    for c in all_raw:
        q_norm = c["question"].strip()
        if q_norm not in seen_questions:
            seen_questions.add(q_norm)
            unique_cases.append(c)

    print(
        f"📊 ข้อมูลทั้งหมดหลังตัดข้อซ้ำ: {len(unique_cases)} ข้อ (จากเดิม" f" {len(all_raw)} ข้อ)"
    )

    # 4. จัดกลุ่มตามประเภทคำถาม (Stratified)
    by_type = defaultdict(list)
    for c in unique_cases:
        by_type[c.get("type", "direct_lookup")].append(c)

    dev_cases = []
    test_cases = []

    print("\nสัดส่วนแต่ละหมวดคำถาม:")
    for q_type, group in by_type.items():
        random.shuffle(group)
        split_idx = int(len(group) * DEV_RATIO)
        dev_cases.extend(group[:split_idx])
        test_cases.extend(group[split_idx:])
        print(
            f"- {q_type:<15}: รวม {len(group):>3} ข้อ | Dev:"
            f" {split_idx:>3} ข้อ | Test: {len(group) - split_idx:>3} ข้อ"
        )

    # 5. สุ่มสลับและรัน ID ใหม่แบบเป็นระเบียบ
    random.shuffle(dev_cases)
    random.shuffle(test_cases)

    for i, c in enumerate(dev_cases, 1):
        c["id"] = f"dev-{i:03d}"

    for i, c in enumerate(test_cases, 1):
        c["id"] = f"test-{i:03d}"

    # 6. บันทึกผลลงไฟล์
    out_dir = Path("data/eval")
    with open(out_dir / "dev.jsonl", "w", encoding="utf-8") as f:
        for c in dev_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with open(out_dir / "test.jsonl", "w", encoding="utf-8") as f:
        for c in test_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(
        f"\n✅ บันทึกสำเร็จ!\n- dev.jsonl: {len(dev_cases)} ข้อ\n- test.jsonl:"
        f" {len(test_cases)} ข้อ"
    )


if __name__ == "__main__":
    main()
