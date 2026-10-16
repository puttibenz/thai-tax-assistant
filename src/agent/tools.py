import logging
from pathlib import Path
from typing import Any

from src.chunking.schema import Chunk

logger = logging.getLogger(__name__)


def calculate_tax(
    income_40_1: float = 0.0,
    income_40_2: float = 0.0,
    other_income: float = 0.0,
    income_other: float | None = None,
    deductions: float = 60000.0,
    social_security: float = 0.0,
    provident_fund: float = 0.0,
    other_deductions: float = 0.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """คำนวณภาษีเงินได้บุคคลธรรมดาของไทย (ปีภาษี 2568) แบบ 100% Deterministic.

    ลำดับการคำนวณ:
    1. หักค่าใช้จ่ายเงินได้ 40(1) และ 40(2) รวมกัน 50% สูงสุด 100,000 บาท ตาม ม. 42 ทวิ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]
    2. หักค่าลดหย่อน (ส่วนตัวขั้นต่ำ 60,000 + ประกันสังคม + กองทุน + อื่นๆ)
    3. คำนวณภาษีวิธีที่ 1: อัตราก้าวหน้า (Progressive Tax Rates)
    4. คำนวณภาษีวิธีที่ 2: ภาษีขั้นต่ำ 0.5% จากเงินได้พึงประเมิน 40(2)-(8) (ถ้าเงินได้ประเภทดังกล่าว >= 120,000 บาท)
    5. สรุปภาษีที่ต้องชำระ (จำนวนที่มากกว่าระหว่างวิธีที่ 1 และ 2)

    หมายเหตุ: ตัวเลขอัตราภาษีและเกณฑ์ลดหย่อนอ้างอิงตามประมวลรัษฎากร [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]
    """
    # รองรับกรณีโมเดลส่งชื่อตัวแปรสลับเป็น income_other
    if income_other is not None and float(other_income) == 0.0:
        other_income = float(income_other)

    inc_40_1 = float(income_40_1)
    inc_40_2 = float(income_40_2)
    inc_other = float(other_income)

    # 1. รายได้รวม
    earned_income = inc_40_1 + inc_40_2
    total_income = earned_income + inc_other

    # 2. หักค่าใช้จ่าย 40(1) และ 40(2) รวมกัน 50% สูงสุด 100,000 บาท ตาม ม. 42 ทวิ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]
    expense_earned = min(earned_income * 0.5, 100000.0)
    income_after_expense = (earned_income - expense_earned) + inc_other

    # 3. รวมค่าลดหย่อน (ผู้มีเงินได้ทุกคนได้ลดหย่อนส่วนตัวขั้นต่ำ 60,000 บาทตาม ม. 47(1)(ก))
    personal_deduction = max(float(deductions), 60000.0)
    total_deductions = (
        personal_deduction
        + float(social_security)
        + float(provident_fund)
        + float(other_deductions)
    )

    # 4. เงินได้สุทธิ
    net_taxable_income = max(0.0, income_after_expense - total_deductions)

    # 5. คำนวณภาษีวิธีที่ 1: อัตราภาษีก้าวหน้า
    brackets = [
        (150000.0, 0.00),
        (150000.0, 0.05),  # 150,001 - 300,000
        (200000.0, 0.10),  # 300,001 - 500,000
        (250000.0, 0.15),  # 500,001 - 750,000
        (250000.0, 0.20),  # 750,001 - 1,000,000
        (1000000.0, 0.25),  # 1,000,001 - 2,000,000
        (3000000.0, 0.30),  # 2,000,001 - 5,000,000
        (float("inf"), 0.35),  # > 5,000,000
    ]

    remaining_income = net_taxable_income
    tax_method_1 = 0.0
    bracket_breakdowns = []

    for bracket_size, rate in brackets:
        if remaining_income <= 0:
            break
        taxable_in_bracket = min(remaining_income, bracket_size)
        tax_in_bracket = taxable_in_bracket * rate
        tax_method_1 += tax_in_bracket
        if rate > 0:
            bracket_breakdowns.append(
                {
                    "taxable_amount": taxable_in_bracket,
                    "rate": rate,
                    "tax": tax_in_bracket,
                }
            )
        remaining_income -= taxable_in_bracket

    # 6. คำนวณภาษีวิธีที่ 2: ม. 48(2) สำหรับเงินได้พึงประเมิน 40(2)-(8) รวมกัน >= 120,000
    income_non_40_1 = inc_40_2 + inc_other
    tax_method_2 = 0.0
    if income_non_40_1 >= 120000.0:
        calc_method_2 = income_non_40_1 * 0.005
        # ถ้าคำนวณได้ไม่เกิน 5,000 บาท ได้รับการยกเว้น
        if calc_method_2 > 5000.0:
            tax_method_2 = calc_method_2

    final_tax = max(tax_method_1, tax_method_2)

    statutory_citations = [
        "ม. 40(1)",
        "ม. 40(2)",
        "ม. 42 ทวิ",
        "ม. 47(1)(ก)",
        "ม. 48(1)",
        "ม. 48(2)",
    ]
    if float(social_security) > 0:
        statutory_citations.append("ม. 47(1)(โ)")

    summary_text = (
        f"ผลการคำนวณภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568:\n"
        f"- เงินได้พึงประเมินรวม: {total_income:,.2f} บาท (40(1): {inc_40_1:,.2f}, 40(2): {inc_40_2:,.2f}, อื่นๆ: {inc_other:,.2f})\n"
        f"- หักค่าใช้จ่าย 40(1)+(2) รวมกัน: {expense_earned:,.2f} บาท\n"
        f"- หักลดหย่อนรวม: {total_deductions:,.2f} บาท\n"
        f"- เงินได้สุทธิ: {net_taxable_income:,.2f} บาท\n"
        f"- ภาษีคำนวณตามอัตราก้าวหน้า: {tax_method_1:,.2f} บาท\n"
        f"- ภาษีขั้นต่ำ 0.5% (ถ้ามี): {tax_method_2:,.2f} บาท\n"
        f"- ยอดภาษีสุทธิที่ต้องชำระ: {final_tax:,.2f} บาท (หรือ {int(final_tax):,} บาท)\n"
        f"วิธีการคำนวณ: {'วิธีที่ 1 (อัตราก้าวหน้า)' if final_tax == tax_method_1 else 'วิธีที่ 2 (ภาษีขั้นต่ำ 0.5%)'}\n"
        f"[อ้างอิงมาตราที่เกี่ยวข้อง: {', '.join(statutory_citations)} [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]]"
    )

    return {
        "tax_year": 2568,
        "total_income": total_income,
        "expense_deducted": expense_earned,
        "total_deductions": total_deductions,
        "net_taxable_income": net_taxable_income,
        "tax_method_1_progressive": tax_method_1,
        "tax_method_2_min_tax": tax_method_2,
        "final_tax_payable": final_tax,
        "final_tax_payable_thb": f"{final_tax:,.2f} บาท",
        "calculation_method_used": "วิธีที่ 1 (อัตราก้าวหน้า)"
        if final_tax == tax_method_1
        else "วิธีที่ 2 (ภาษีขั้นต่ำ 0.5%)",
        "bracket_details": bracket_breakdowns,
        "summary": summary_text,
        "statutory_citations": statutory_citations,
    }


class TaxTools:
    """ชุดเครื่องมือค้นหากฎหมายและคำนวณภาษีสำหรับ ThaiTax Agent."""

    def __init__(
        self,
        chunks_path: str = "data/processed/chunks.jsonl",
        retriever: Any = None,
    ):
        """กำหนดค่าเริ่มต้นคลังข้อมูลสำหรับเครื่องมือ."""
        self.chunks_path = Path(chunks_path)
        self.chunks: list[Chunk] = []
        self.retriever = retriever
        self._load_chunks()

    def _load_chunks(self) -> None:
        """โหลดข้อมูลกฎหมายจาก chunks.jsonl ถ้ามีไฟล์อยู่จริง."""
        if not self.chunks_path.exists():
            return
        try:
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        self.chunks.append(Chunk.model_validate_json(line_str))
        except Exception as e:  # noqa: BLE001
            print(f"Warning: Failed to load chunks in TaxTools: {e}")

    def search_law(
        self, query: str, year: int = 2568, top_k: int = 3
    ) -> list[dict[str, Any]]:
        """ค้นหาตัวบทกฎหมายและคำแนะนำที่เกี่ยวข้องกับข้อความคำถาม."""
        if self.retriever is not None:
            try:
                results = None
                if hasattr(self.retriever, "search"):
                    results = self.retriever.search(query, limit=top_k)
                elif hasattr(self.retriever, "retrieve"):
                    results = self.retriever.retrieve(query, top_k=top_k)

                if results:
                    formatted_results = []
                    for r in results:
                        meta = r.get("metadata", {}) if isinstance(r, dict) else {}
                        article_no = r.get("article_no") or meta.get("article_no") or ""
                        source = r.get("source") or meta.get("source") or ""
                        tax_year = r.get("tax_year") or meta.get("tax_year") or year
                        formatted_results.append(
                            {
                                "article_no": str(article_no),
                                "text": r.get("text", "")[:400],
                                "source": str(source),
                                "tax_year": tax_year,
                            }
                        )
                    return formatted_results
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Retriever search failed, falling back to keyword lookup: %s", e
                )

        # Fallback keyword lookup บน memory chunks
        matches = []
        q_lower = query.lower()
        for chunk in self.chunks:
            if q_lower in chunk.text.lower() or (
                chunk.metadata.article_no and chunk.metadata.article_no in query
            ):
                matches.append(
                    {
                        "article_no": chunk.metadata.article_no or "ทั่วไป",
                        "text": chunk.text[:300],
                        "source": chunk.metadata.source,
                        "tax_year": chunk.metadata.tax_year,
                    }
                )
                if len(matches) >= top_k:
                    break

        return (
            matches
            if matches
            else [{"message": f"ไม่พบตัวบทกฎหมายที่ตรงกับคำค้นหา: '{query}'"}]
        )

    def get_article(self, article_no: str) -> dict[str, Any]:
        """ดึงตัวบทมาตราฉบับเต็มโดยตรงเมื่อทราบเลขมาตรา เช่น 'ม. 40(1)' หรือ '40'."""
        clean_no = article_no.replace("ม.", "").replace("มาตรา", "").strip()

        for chunk in self.chunks:
            chunk_article = (
                (chunk.metadata.article_no or "")
                .replace("ม.", "")
                .replace("มาตรา", "")
                .strip()
            )
            if clean_no == chunk_article or (
                clean_no in chunk_article and len(clean_no) > 1
            ):
                return {
                    "article_no": chunk.metadata.article_no,
                    "source": chunk.metadata.source,
                    "text": chunk.text,
                    "status": chunk.metadata.status.value,
                    "tax_year": chunk.metadata.tax_year,
                }

        return {
            "error": f"ไม่พบมาตรา '{article_no}' ในฐานข้อมูล [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]",
        }

    def check_effective_date(self, article_no: str, year: int = 2568) -> dict[str, Any]:
        """ตรวจสอบสถานะการมีผลบังคับใช้ของกฎหมายในปีภาษีที่กำหนด."""
        article = self.get_article(article_no)
        if "error" in article:
            return article

        return {
            "article_no": article.get("article_no"),
            "status": article.get("status", "active"),
            "target_year": year,
            "is_applicable": article.get("status") != "repealed",
            "effective_date": article.get(
                "effective_date", "มีผลใช้บังคับตามประมวลรัษฎากรปัจจุบัน"
            ),
        }

    def get_tools_map(self) -> dict[str, Any]:
        """คืนค่า dictionary ของ tool callables สำหรับส่งให้ AgentLoop."""
        return {
            "calculate_tax": calculate_tax,
            "search_law": self.search_law,
            "get_article": self.get_article,
            "check_effective_date": self.check_effective_date,
        }
