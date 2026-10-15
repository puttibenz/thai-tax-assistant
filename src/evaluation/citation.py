import re


def normalize_citation(citation: str) -> str:
    cleaned = re.sub(r"^(?:ม\.|มาตรา)\s*", "", citation.strip())
    return re.sub(r"\s+", "", cleaned)


def extract_citations(text: str) -> list[str]:
    # 1. ดึงรูปแบบที่มีวงเล็บก้ามปู เช่น [ม. 40(1)] หรือ [มาตรา 47]
    bracket_pattern = r"\[(?:ม\.|มาตรา)\s*([^\]]+)\]"
    bracket_matches = re.findall(bracket_pattern, text)

    # 2. ดึงรูปแบบภาษาธรรมชาติ เช่น มาตรา 40(1), ม. 42 ทวิ, มาตรา 47(1)(ก)
    text_pattern = r"(?:มาตรา|ม\.)\s*([0-9]+(?:\([0-9]+[ก-ฮa-zA-Z]*\))*(?:\s*ทวิ)?)"
    text_matches = re.findall(text_pattern, text)

    all_raw = bracket_matches + text_matches
    normalized = [normalize_citation(m) for m in all_raw if normalize_citation(m)]

    return list(dict.fromkeys(normalized))


def is_citation_supported(citation: str, chunks: list[dict]) -> bool:
    base_article = re.split(r"[\(\s]", citation)[0]

    for chunk in chunks:
        chunk_art = normalize_citation(str(chunk.get("article_no") or ""))
        content = chunk.get("content") or ""

        # 1. ตรงกับ metadata article_no (ทั้งแบบเต็มหรือมาตราหลักตรงกัน)
        if chunk_art and (citation == chunk_art or base_article == chunk_art):
            return True
        # 2. ปรากฏในเนื้อหา chunk (เช่น มีคำว่า 'มาตรา 40' หรือ 'ม. 40' ในข้อความ)
        pattern = rf"(?:มาตรา|ม\.)\s*{re.escape(base_article)}(?!\d)"
        if re.search(pattern, content):
            return True
    return False


def verify_citations(answer: str, chunks: list[dict]) -> dict:
    # กรณีคำตอบว่างเปล่า (เกิด error จาก API)
    if not answer or not answer.strip():
        return {
            "cited_articles": [],
            "supported_citations": [],
            "hallucinated_citations": [],
            "precision": 0.0,
            "has_hallucination": False,
        }

    cited = extract_citations(answer)

    # กรณีไม่มีการอ้างอิงเลย (เช่น ตอบปฏิเสธ)
    if not cited:
        return {
            "cited_articles": [],
            "supported_citations": [],
            "hallucinated_citations": [],
            "precision": 1.0,  # ไม่มีการอ้างมั่ว ถือว่า precision สมบูรณ์
            "has_hallucination": False,
        }

    supported = [c for c in cited if is_citation_supported(c, chunks)]
    hallucinated = [c for c in cited if c not in supported]
    precision = len(supported) / len(cited)

    return {
        "cited_articles": cited,
        "supported_citations": supported,
        "hallucinated_citations": hallucinated,
        "precision": round(precision, 4),
        "has_hallucination": len(hallucinated) > 0,
    }
