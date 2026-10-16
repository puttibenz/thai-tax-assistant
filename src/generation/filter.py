import difflib
import json
from pathlib import Path

from src.evaluation.citation import extract_citations
from src.generation.prompt import REFUSAL_INSUFFICIENT_CONTEXT, REFUSAL_OUT_OF_SCOPE


class SyntheticDataFilter:
    def __init__(
        self,
        eval_paths: list[str] | None = None,
        similarity_threshold: float = 0.75,
    ):
        self.similarity_threshold = similarity_threshold
        self.eval_paths = eval_paths or [
            "data/eval/test.jsonl",
            "data/eval/dev.jsonl",
        ]
        self.eval_questions = self._load_eval_questions()

    def _load_eval_questions(self) -> list[str]:
        questions = []
        for path_str in self.eval_paths:
            p = Path(path_str)
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        q = item.get("question") or item.get("query")
                        if q:
                            questions.append(q.strip())
                    except json.JSONDecodeError:
                        continue
        return questions

    def extract_question_and_answer(
        self, record: dict
    ) -> tuple[str | None, str | None]:
        messages = record.get("messages", [])
        if len(messages) < 3:
            return None, None

        user_content = messages[1].get("content", "")
        assistant_content = messages[2].get("content", "")

        if "คำถาม:\n" in user_content:
            question = user_content.split("คำถาม:\n", 1)[1].strip()
        else:
            question = user_content.strip()

        return question, assistant_content.strip()

    def check_leakage(self, question: str) -> tuple[bool, float, str]:
        if not self.eval_questions or not question:
            return False, 0.0, ""

        max_ratio = 0.0
        matched_q = ""
        for eval_q in self.eval_questions:
            ratio = difflib.SequenceMatcher(None, question, eval_q).ratio()
            if ratio > max_ratio:
                max_ratio = ratio
                matched_q = eval_q
            if max_ratio >= self.similarity_threshold:
                return True, max_ratio, matched_q

        return False, max_ratio, matched_q

    def validate_quality(
        self, record: dict, question: str, answer: str
    ) -> tuple[bool, str]:
        if not question or len(question) < 5:
            return False, "question_too_short"
        if not answer or len(answer) < 5:
            return False, "answer_too_short"

        metadata = record.get("metadata", {})
        behavior_type = metadata.get("behavior_type", "grounded")

        if behavior_type == "refusal":
            # ตรวจสอบว่ามีข้อความปฏิเสธมาตรฐาน
            if (
                REFUSAL_INSUFFICIENT_CONTEXT not in answer
                and REFUSAL_OUT_OF_SCOPE not in answer
            ):
                return False, "refusal_text_mismatch"
            # คำตอบปฏิเสธไม่ควรมีการอ้างมาตรา
            citations = extract_citations(answer)
            if citations:
                return False, "refusal_contains_citation"
            return True, "ok"

        # Grounded sample: ต้องมี citation อย่างน้อย 1 มาตรา
        citations = extract_citations(answer)
        if not citations:
            return False, "missing_citation"

        # ไม่ควรมีข้อความปฏิเสธในตัวอย่าง grounded
        if REFUSAL_INSUFFICIENT_CONTEXT in answer or REFUSAL_OUT_OF_SCOPE in answer:
            return False, "grounded_contains_refusal"

        return True, "ok"

    def filter_record(self, record: dict) -> tuple[bool, str]:
        question, answer = self.extract_question_and_answer(record)
        if question is None or answer is None:
            return False, "invalid_schema"

        is_leak, ratio, matched_q = self.check_leakage(question)
        if is_leak:
            return (
                False,
                f"leakage_detected (sim={ratio:.2f} with '{matched_q[:30]}...')",
            )

        is_valid, reason = self.validate_quality(record, question, answer)
        if not is_valid:
            return False, reason

        return True, "passed"

    def filter_file(
        self,
        input_path: str = "data/processed/synthetic_raw.jsonl",
        output_path: str = "data/processed/synthetic_filtered.jsonl",
    ) -> dict:
        in_p = Path(input_path)
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if not in_p.exists():
            print(f"[Warning]: Input file not found: {input_path}")
            return {"total": 0, "passed": 0, "dropped": 0}

        stats = {
            "total": 0,
            "passed": 0,
            "dropped_leakage": 0,
            "dropped_quality": 0,
            "dropped_schema": 0,
        }

        with (
            open(in_p, encoding="utf-8") as f_in,
            open(out_p, "w", encoding="utf-8") as f_out,
        ):
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                stats["total"] += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    stats["dropped_schema"] += 1
                    continue

                passed, reason = self.filter_record(record)
                if passed:
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stats["passed"] += 1
                else:
                    if "leakage" in reason:
                        stats["dropped_leakage"] += 1
                    elif "schema" in reason:
                        stats["dropped_schema"] += 1
                    else:
                        stats["dropped_quality"] += 1

        stats["pass_rate"] = (
            round((stats["passed"] / stats["total"]) * 100, 2)
            if stats["total"] > 0
            else 0.0
        )
        return stats
