import json
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from src.generation.prompt import (
    SYSTEM_INSTRUCTION,
    build_grounded_gen_prompt,
    build_refusal_gen_prompt,
)

load_dotenv()


class SyntheticDataGenerator:
    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str = "gemini-3.5-flash-lite",
        chunks_path: str = "data/processed/chunks.jsonl",
        output_path: str = "data/processed/synthetic_raw.jsonl",
    ):
        self.model_name = model_name
        self.chunks_path = Path(chunks_path)
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = client or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.chunks = self._load_chunks()

    def _load_chunks(self) -> list[dict]:
        if not self.chunks_path.exists():
            print(f"[Warning]: Chunks file not found at {self.chunks_path}")
            return []
        chunks = []
        with open(self.chunks_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        return chunks

    def _call_llm(
        self, prompt: str, max_retries: int = 3, retry_delay: float = 5.0
    ) -> str:
        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                return response.text or ""
            except Exception as e:  # noqa: BLE001
                err_msg = str(e)
                if "perday" in err_msg.lower() or "limit: 20" in err_msg:
                    print(f"[Daily Limit Reached]: {err_msg[:120]}...", flush=True)
                    return ""
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    print(
                        f"[Rate Limit]: 429 hit. Waiting {retry_delay}s before retry ({attempt}/{max_retries})...",
                        flush=True,
                    )
                    time.sleep(retry_delay)
                else:
                    print(f"[GenAI Error]: {e}", flush=True)
                    return ""
        return ""

    def _clean_and_parse_json(self, raw_text: str) -> dict | None:
        # 1. ดึงเฉพาะเนื้อหาใน markdown code block ถ้ามี หรือใช้ raw text
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        cleaned = match.group(1).strip() if match else raw_text.strip()
        try:
            data = json.loads(cleaned)
            # ตรวจสอบว่ามีคีย์ question และ answer ครบ
            if isinstance(data, dict) and "question" in data and "answer" in data:
                return data
        except (json.JSONDecodeError, TypeError) as e:
            print(f"[Parse Error]: {e} | Raw: {raw_text[:80]}...")
        return None

    def format_to_sharegpt(
        self, chunk: dict, qa_data: dict, behavior_type: str
    ) -> dict:
        chunk_text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})

        return {
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": f"บริบทเอกสารอ้างอิง:\n{chunk_text}\n\nคำถาม:\n{qa_data['question']}",
                },
                {"role": "assistant", "content": qa_data["answer"]},
            ],
            "metadata": {
                "chunk_id": chunk.get("chunk_id"),
                "article_no": metadata.get("article_no"),
                "behavior_type": behavior_type,  # "grounded" หรือ "refusal"
                "generator_model": self.model_name,
            },
        }

    def generate(
        self,
        num_samples: int = 50,
        refusal_ratio: float = 0.3,
        seed: int | None = 42,
        delay_seconds: float = 4.5,
    ) -> int:
        if not self.chunks:
            print("[Error]: No chunks loaded to generate dataset.", flush=True)
            return 0

        if seed is not None:
            random.seed(seed)

        out_file = Path(self.output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        success_count = 0
        attempts = 0
        max_attempts = num_samples * 2

        with open(out_file, "a", encoding="utf-8") as f:
            while success_count < num_samples and attempts < max_attempts:
                attempts += 1
                chunk = random.choice(self.chunks)
                is_refusal = random.random() < refusal_ratio

                # เลือก Prompt ตามพฤติกรรม
                prompt = (
                    build_refusal_gen_prompt(chunk["text"])
                    if is_refusal
                    else build_grounded_gen_prompt(chunk["text"])
                )
                raw_res = self._call_llm(prompt)
                qa_data = self._clean_and_parse_json(raw_res)

                if qa_data:
                    sample_type = "refusal" if is_refusal else "grounded"
                    record = self.format_to_sharegpt(chunk, qa_data, sample_type)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    success_count += 1
                    print(
                        f" -> Generated sample {success_count}/{num_samples} ({sample_type})",
                        flush=True,
                    )

                if delay_seconds > 0 and success_count < num_samples:
                    time.sleep(delay_seconds)

        return success_count
