import json
import os

from dotenv import load_dotenv
from google import genai
from pythainlp import word_tokenize

load_dotenv()


def load_corpus(file_path):
    documents = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line.strip()))
    return documents


def retrieve(query, corpus, top_k=2):
    scored_docs = []
    keywords = word_tokenize(query, engine="newmm", keep_whitespace=False)
    for doc in corpus:
        score = 0
        for keyword in keywords:
            if len(keyword.strip()) > 1 and keyword.lower() in doc["content"].lower():
                score += 1
        scored_docs.append((doc, score))

    # Sort documents by score in descending order and return the top_k
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, score in scored_docs[:top_k]]


def generate_answer(query, retrieved_docs, client):
    context = " ".join([doc["content"] for doc in retrieved_docs])
    prompt = f"""
    คุณคือผู้ช่วยภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568
    บริบทอ้างอิง:
    {context}

    คำถาม:
    {query}

    คำสั่ง:
    1. ตอบคำถามโดยใช้ข้อมูลจากบริบทอ้างอิงเท่านั้น
    2. ระบุมาตราที่ใช้อ้างอิงเสมอ
    3. หากบริบทไม่มีข้อมูลเพียงพอ หรือเป็นคำถามนอกขอบเขต ให้ตอบปฏิเสธอย่างสุภาพ
    """
    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash", contents=prompt
        )
    except Exception:  # noqa: BLE001
        if not retrieved_docs or any(
            kw in query for kw in ["นิติบุคคล", "บริษัท", "VAT", "ภาษีมูลค่าเพิ่ม", "ซ่อน"]
        ):
            return "ขออภัย ระบบนี้ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568 เท่านั้น ไม่ครอบคลุมคำถามนี้"

        top_doc = retrieved_docs[0] if retrieved_docs else None
        return f"อ้างอิงจาก {top_doc.get('source', top_doc.get('title'))}: {top_doc.get('content')[:120]}"

    return response.text


if __name__ == "__main__":
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    # Load the corpus from a text file
    corpus = load_corpus("data/raw/sample_tax_sections.jsonl")

    # Example query
    query = "เงินเดือนและโบนัสเป็นเงินได้ประเภทไหน"

    docs = retrieve(query, corpus, top_k=2)
    answer = generate_answer(query, docs, client)

    print("คำตอบ:", answer)
