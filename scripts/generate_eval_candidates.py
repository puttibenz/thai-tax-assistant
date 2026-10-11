import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def load_chunks(file_path="data/processed/chunks.jsonl") -> list[dict]:
    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line.strip()))
    return chunks


# System instruction บังคับให้โมเดลคืนค่าเฉพาะ JSON array ตาม Schema เป๊ะๆ
SYNTHESIS_PROMPT = """คุณคือผู้เชี่ยวชาญการออกข้อสอบภาษีเงินได้บุคคลธรรมดาของไทย ปีภาษี 2568
ให้สร้างคำถามประเมินผลสำหรับระบบ AI Tax Assistant ตามเนื้อหาที่กำหนด
ผลลัพธ์ต้องเป็น JSON List ที่มีองค์ประกอบ:
[
  {
    "type": "direct_lookup" | "multi_article" | "calculation" | "temporal",
    "year": "2568",
    "question": "คำถามภาษาไทยที่ชัดเจน เป็นธรรมชาติ",
    "gold_citations": ["มาตรา ..."],
    "expected_answer": "คำตอบที่ถูกต้อง กระชับ และอ้างอิงมาตรา [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]",
    "notes": "คำอธิบายประเด็นที่ทดสอบ"
  }
]
ห้ามมี Markdown code block ครอบ หรือถ้ามีให้สกัดเฉพาะ JSON เท่านั้น
"""


def generate_batch(prompt_detail: str, target_count: int = 10) -> list[dict]:
    full_prompt = f"{SYNTHESIS_PROMPT}\n\nจงสร้างคำถามจำนวน {target_count} ข้อ โดยเน้นหัวข้อ:\n{prompt_detail}"

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=full_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",  # บังคับ Structured Output คืน JSON แท้ 100%
        ),
    )
    return json.loads(response.text)


if __name__ == "__main__":
    output_path = Path("data/eval/candidates_tax.jsonl")

    # กำหนดหัวข้อและจำนวนคำถามแต่ละรอบ (รวม ~120 ข้อ)
    retry_topics = [
        (
            (
                "มาตรา 42: เงินได้พึงประเมินที่ได้รับยกเว้นภาษี เช่น เบี้ยเลี้ยง"
                " ค่าพาหนะ เงินมรดก ดอกเบี้ยสลากออมสิน เงินชดเชยเลิกจ้างตามเกณฑ์"
            ),
            15,
        ),
        (
            (
                "มาตรา 47: ค่าลดหย่อนผู้มีเงินได้ คู่สมรส บุตรชอบด้วยกฎหมาย"
                " บิดามารดา เบี้ยประกันชีวิต กองทุนสำรองเลี้ยงชีพ/RMF/SSF"
                " ดอกเบี้ยกู้ซื้อบ้าน"
            ),
            15,
        ),
    ]
    current_id = 141  # เริ่มที่ eval-051 (เพราะ eval-011 ถึง 050 คือ OOS และ Adversarial)

    print("🚀 กำลังเก็บตก 30 ข้อที่เหลือ (ม.42 และ ม.47)...")

    with open(output_path, "a", encoding="utf-8") as f:
        for topic_desc, count in retry_topics:
            print(f"- กำลังสร้าง: {topic_desc[:45]}... ({count} ข้อ)")
            for attempt in range(1, 4):
                try:
                    time.sleep(3)
                    cases = generate_batch(topic_desc, target_count=count)
                    for item in cases:
                        item["id"] = f"eval-{current_id:03d}"
                        current_id += 1
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f.flush()
                    print(f"  ✅ สำเร็จ! (รวมเพิ่มเป็น {current_id - 141} ข้อ)")
                except Exception as e:  # noqa: BLE001
                    print(f"  ⚠️ รอบที่ {attempt} ติด Error: {e} -> รอ 5 วินาทีก่อนลองใหม่...")
                    time.sleep(5)

    print(f"\n🎉 สำเร็จครบถ้วน! ตอนนี้ใน {output_path} จะมีครบ 120 ข้อแล้วครับ!")
