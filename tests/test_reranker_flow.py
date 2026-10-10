from unittest.mock import MagicMock, patch

from src.retrieval.reranker import Reranker


def test_reranker_flow():
    # 1. จำลอง Candidates 3 ชิ้น
    candidates = [
        {"chunk_id": "chunk-1", "text": "ข้อความที่ 1 (ตรงปานกลาง)", "score": 0.02},
        {"chunk_id": "chunk-2", "text": "ข้อความที่ 2 (ตรงมากที่สุด)", "score": 0.01},
        {"chunk_id": "chunk-3", "text": "ข้อความที่ 3 (ไม่ตรงเลย)", "score": 0.03},
    ]

    with patch("src.retrieval.reranker.CrossEncoder") as mock_ce_cls:
        mock_model = MagicMock()
        # จำลองคะแนนความเกี่ยวข้อง: chunk-1 ได้ 0.5, chunk-2 ได้ 0.95, chunk-3 ได้ 0.1
        mock_model.predict.return_value = [0.5, 0.95, 0.1]
        mock_ce_cls.return_value = mock_model

        reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")

        # 2. ทดสอบการ Rerank คำถาม "คำถามทดสอบ" ขอ Top 2
        results = reranker.rerank(query="คำถามทดสอบ", candidates=candidates, limit=2)

        # 3. ยืนยันว่าโมเดลถูกเรียกด้วย Input Pairs ที่ถูกต้อง
        expected_pairs = [
            ["คำถามทดสอบ", "ข้อความที่ 1 (ตรงปานกลาง)"],
            ["คำถามทดสอบ", "ข้อความที่ 2 (ตรงมากที่สุด)"],
            ["คำถามทดสอบ", "ข้อความที่ 3 (ไม่ตรงเลย)"],
        ]
        mock_model.predict.assert_called_with(expected_pairs, show_progress_bar=False)

        # 4. ยืนยันการจัดอันดับ: chunk-2 (คะแนน 0.95) ต้องขึ้นอันดับ 1
        assert len(results) == 2
        assert results[0]["chunk_id"] == "chunk-2"
        assert results[0]["score"] == 0.95

        assert results[1]["chunk_id"] == "chunk-1"
        assert results[1]["score"] == 0.5

        # 5. ทดสอบ Edge Case: ส่ง candidates ว่าง หรือ limit <= 0
        assert reranker.rerank(query="คำถาม", candidates=[], limit=5) == []
        assert reranker.rerank(query="คำถาม", candidates=candidates, limit=0) == []
