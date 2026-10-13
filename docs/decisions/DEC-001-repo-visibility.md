# DEC-001: การเลือกประเภท Repository (Private vs Public)

- **สถานะ:** Accepted
- **วันที่:** 2026-10-07
- **ผู้มีส่วนร่วม:** ผู้พัฒนา

## 1. บริบท (Context)
โปรเจกต์ ThaiTax Assistant เป็นโปรเจกต์เรียนรู้แบบ End-to-End บนบัญชี GitHub ฟรี ซึ่งมีข้อจำกัดและฟีเจอร์ที่แตกต่างกันระหว่าง Private และ Public repository:
- **Private:** ปลอดภัยต่อการหลุดของข้อมูลดิบ/ลิขสิทธิ์ และ Secret ในช่วงพัฒนา แต่บัญชีฟรีไม่บังคับ Branch Protection Rulesets จริง และมีโควตา GitHub Actions 2,000 นาที/เดือน
- **Public:** ใช้ Branch Protection ได้จริง และ GitHub Actions runner ฟรีไม่จำกัด แต่ประวัติ commit ทุกอย่างจะเปิดสู่สาธารณะถาวร เสี่ยงต่อการหลุดของ Secret และข้อมูลที่ยังไม่เคลียร์เรื่องลิขสิทธิ์

## 2. การตัดสินใจ (Decision)
เลือกเริ่มต้นด้วย **Private Repository** ตลอดช่วงการพัฒนา (สัปดาห์ที่ 1–13) และตั้งเป้าพิจารณาเปิดเป็น Public ในสัปดาห์ที่ 14 หลังผ่าน Checklist ความพร้อม (Public Readiness Checklist)

## 3. ผลที่ตามมาและแนวทางรับมือ (Consequences & Mitigations)
1. **เรื่อง Branch Protection:** เนื่องจาก Private repo บนบัญชีฟรีไม่ล็อก `main` อัตโนมัติ จึงต้องใช้วินัยของตนเองร่วมกับเครื่องมือในเครื่อง:
   - ติดตั้ง hook `no-commit-to-branch` ของ `pre-commit` เพื่อป้องกันการ commit ตรงเข้า `main`
   - ยึดกติกาการเปิด Pull Request (PR) และ Squash Merge ทุกครั้ง
2. **เรื่องโควตา GitHub Actions (2,000 นาที/เดือน):**
   - รัน Full Evaluation บนเครื่องตัวเอง (Local) เท่านั้น
   - ใน CI ให้รันเฉพาะ Lint, Unit tests และ Smoke tests ชุดเล็กที่รวดเร็ว
   - ใส่ Path Filters เพื่อไม่ให้ CI รันโดยไม่จำเป็น (เช่น เมื่อแก้เฉพาะเอกสารใน `docs/`)
