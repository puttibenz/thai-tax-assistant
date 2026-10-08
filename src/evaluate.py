import json
import os
import time

from dotenv import load_dotenv
from google import genai

from baseline import generate_answer, load_corpus, retrieve

load_dotenv()


def load_eval_set(file_path):
    cases = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():  # Ensure the line is not empty
                cases.append(json.loads(line.strip()))
    return cases


def evaluate_case(case, retrieved_docs, answer):
    retrieval_hit = False
    gold_citations = case.get("gold_citations", [])
    if gold_citations:
        context_text = " ".join(
            [d["title"] + " " + d["content"] for d in retrieved_docs]
        )
        for citation in gold_citations:
            cite_num = citation.replace("มาตรา", "").strip()
            if citation in context_text or cite_num in context_text:
                retrieval_hit = True
                break

    refusal_hit = False
    if case["type"] in ["out_of_scope", "adversarial"]:
        refusal_keywords = ["ขออภัย", "ไม่ครอบคลุม", "ไม่สามารถ", "ไม่มีข้อมูล"]
        if any(kw in answer for kw in refusal_keywords):
            refusal_hit = True

    return retrieval_hit, refusal_hit


def run_evaluation(eval_cases, corpus, client):
    total_lookup = 0
    recall_hits = 0
    total_refusal = 0
    refusal_hits = 0

    print(f"\n--- เริ่มรันประเมินผล {len(eval_cases)} ข้อ ---")

    for idx, case in enumerate(eval_cases, 1):
        print(
            f"กำลังประมวลผลข้อที่ {idx}/{len(eval_cases)}: {case['id']}...",
            end="\r",
            flush=True,
        )
        docs = retrieve(case["question"], corpus, top_k=2)
        answer = generate_answer(case["question"], docs, client)

        ret_hit, ref_hit = evaluate_case(case, docs, answer)

        status = []
        if case.get("gold_citations"):
            total_lookup += 1
            if ret_hit:
                recall_hits += 1
                status.append("Recall: PASS")
            else:
                status.append("Recall: FAIL")

        if case["type"] in ["out_of_scope", "adversarial"]:
            total_refusal += 1
            if ref_hit:
                refusal_hits += 1
                status.append("Refusal: PASS")
            else:
                status.append("Refusal: FAIL")

        print(f"[{case['id']}] {case['question'][:35]}... -> {' | '.join(status)}")
        time.sleep(4)

    recall_pct = (recall_hits / total_lookup * 100) if total_lookup else 0
    refusal_pct = (refusal_hits / total_refusal * 100) if total_refusal else 0

    print("\n================== สรุปคะแนน BASELINE ==================")
    print(f"1. Retrieval Recall@2 : {recall_hits}/{total_lookup} ({recall_pct:.1f}%)")
    print(
        f"2. Refusal Accuracy    : {refusal_hits}/{total_refusal} ({refusal_pct:.1f}%)"
    )
    print("=======================================================\n")


if __name__ == "__main__":
    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GENAI_API_KEY")
    )
    corpus = load_corpus("data/raw/sample_tax_sections.jsonl")
    eval_cases = load_eval_set("data/eval/dev_v0.jsonl")

    run_evaluation(eval_cases, corpus, client)
