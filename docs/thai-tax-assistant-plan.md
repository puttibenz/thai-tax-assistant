# ThaiTax Assistant — แผนโปรเจกต์ AI Engineer (End-to-End)

> โปรเจกต์เรียนรู้ขนาดใหญ่: สร้างผู้ช่วยตอบคำถามภาษีเงินได้บุคคลธรรมดาของไทย
> ตั้งแต่ data → retrieval → fine-tune → agent → production
> **ผู้ลงมือเขียนโค้ด: คุณ | ผู้ช่วยแนะนำและรีวิว: Antigravity | ศูนย์กลางการทำงาน: GitHub**

- ระยะเวลา: 15 สัปดาห์ = สัปดาห์ที่ 0 (เรียนพื้นฐานภาษี) + 14 สัปดาห์หลัก (20+ ชม./สัปดาห์)
- เครื่อง: RTX 3060 12GB (งานหนักเป็นครั้งคราวเช่า cloud GPU)
- ภาษา: ไทยเป็นหลัก + ศัพท์อังกฤษปนได้
- วันเริ่ม: `____-__-__`

---

## 0. เป้าหมายและขอบเขต

### เป้าหมาย
ระบบที่รับคำถามภาษาไทยเรื่องภาษีเงินได้บุคคลธรรมดา แล้วตอบ **พร้อมอ้างอิงมาตรา/คำแนะนำที่ตรวจสอบได้** และ **ปฏิเสธเมื่อหาแหล่งอ้างอิงไม่พอ** แทนการเดา

### ขอบเขต (In scope)
- ภาษีเงินได้บุคคลธรรมดา (ประมวลรัษฎากรส่วนที่เกี่ยวข้อง, คำแนะนำ/ข้อหารือของกรมสรรพากร)
- ปีภาษีที่เลือก: **ปีภาษี 2568 (ค.ศ. 2025)** ซึ่งเป็นปีล่าสุดที่ผ่านช่วงยื่นแบบแล้ว เงื่อนไขนิ่งกว่าปีที่ยังดำเนินอยู่ (บันทึกเหตุผลใน Decision Log สัปดาห์ที่ 1 และตรวจเงื่อนไข/อัตราของปีนี้จากแหล่งทางการเอง)
- หมายเหตุ: ผู้ลงมือไม่เคยยื่นภาษีเงินได้บุคคลธรรมดามาก่อน จึงมี **สัปดาห์ที่ 0** เพื่อสร้างความเข้าใจโดเมนก่อนเริ่มเขียน eval

### นอกขอบเขต (Non-goals) — ห้ามบานปลาย
- กฎหมายอื่นๆ (แรงงาน, แพ่ง, อาญา)
- ภาษีนิติบุคคล, VAT, ภาษีท้องถิ่น (ทำเป็น stretch ได้หลังจบสัปดาห์ที่ 14 เท่านั้น)
- การเป็นคำปรึกษากฎหมายจริง — ระบบมี disclaimer เสมอ

### เกณฑ์ความสำเร็จ (ตัวเลขเป็น "เป้าตั้งต้น" ให้ปรับหลังได้ baseline ในสัปดาห์ที่ 1-2)

| ตัวชี้วัด | เป้าหมายตั้งต้น |
|---|---|
| Retrieval Recall@5 (บน dev set) | ≥ 0.85 |
| Citation accuracy (มาตราที่อ้างถูกต้องและมีอยู่จริง) | ≥ 0.90 |
| Refusal accuracy (คำถามนอกขอบเขต/ไม่มีข้อมูล) | ≥ 0.90 |
| Calculation accuracy (ใช้ tool คำนวณ) | 100% บน test cases |
| Latency p95 บนเครื่องตัวเอง | กำหนดหลังวัด baseline |

---

## 1. ข้อตกลงการทำงาน (Working Agreement)

> ในเอกสารนี้ "AI" หมายถึง **Antigravity** (IDE แบบ agent-first ของ Google) ซึ่งทำหน้าที่ผู้ช่วยแนะนำและรีวิว

### บทบาท
**AI ทำ:** อธิบายแนวคิด, เสนอทางเลือกพร้อม trade-off, ตั้งคำถามให้คุณคิด, รีวิวโค้ด/PR/การออกแบบ, ช่วยดีบักแบบ hint-first, ออกโจทย์ฝึกและควิซ, ชี้ความเสี่ยงของแผน
**AI ไม่ทำ (ยกเว้นคุณสั่งชัดเจน):** เขียนหรือแก้ไขโค้ดหลักของโปรเจกต์, `git commit` / `git push` / สร้าง branch, รันคำสั่งที่ติดตั้งแพ็กเกจ ลบไฟล์ หรือเปลี่ยนข้อมูล
**คุณทำ:** เขียนโค้ดทั้งหมด, commit/push/เปิด PR เอง, ตัดสินใจทางเทคนิค, จด Decision Log และ Experiment Log, ทำ eval และตรวจข้อเท็จจริงด้านภาษีเอง

### ข้อควรรู้: Antigravity ถูกออกแบบมาให้ "ลงมือเขียนโค้ดแทน"
Antigravity เป็น agent-first IDE ที่เน้นมอบงานให้ agent ทำ (มี Editor View สำหรับเขียนเอง และ Manager View สำหรับสั่งงาน agent) ซึ่งสวนกับเป้าหมายการเรียนรู้ของคุณ จึงต้องตั้งค่าให้เป็น "โหมดผู้ช่วยสอน":

1. **เขียนโค้ดใน Editor View** ใช้ agent panel เพื่อถามและขอรีวิวเท่านั้น โปรเจกต์นี้ไม่จำเป็นต้องใช้ Manager View ที่สั่ง agent ทำงานขนาน
2. **ตั้งระดับอัตโนมัติให้ต่ำ:** เลือกโหมดที่ agent หยุดรอให้คุณตรวจ (ไม่ใช่โหมด agent-driven เต็มรูปแบบ) และตั้งนโยบาย terminal ให้ต้องขออนุญาตก่อนรันคำสั่ง (ปัจจุบันอยู่ที่ Settings → Advanced Settings → Agent → Terminal ชื่อเมนูอาจเปลี่ยนตามเวอร์ชัน)
3. **สร้างไฟล์กติกา** ตามด้านล่าง
4. **ใช้ Git เป็นตาข่ายนิรภัย:** กติกาใน rules เป็นคำสั่งที่โมเดลทำตาม ไม่ใช่กลไกที่บังคับได้ 100% ดังนั้นให้ commit ก่อนเริ่มคุยกับ agent ทุกครั้ง และดู `git diff` หลังจบ ถ้ามีไฟล์ถูกแก้โดยไม่ได้ขอ ให้ `git restore` แล้วตอกย้ำกติกา

### ไฟล์กติกา (Rules) และ Workflows
Antigravity มี **Rules** (คำสั่งประจำโปรเจกต์) และ **Workflows** (prompt ที่บันทึกไว้ เรียกด้วย `/ชื่อ`) ตำแหน่งไฟล์ **เปลี่ยนไปตามเวอร์ชัน** (เช่น `.agent/rules/` กับ `.agents/rules/` และเวอร์ชันใหม่อ่าน `AGENTS.md` ที่ root ด้วย) ให้ตรวจเอกสารของเวอร์ชันที่คุณติดตั้งก่อน แหล่งข้อมูลที่ผมพบระบุว่าแต่ละไฟล์ยาวได้ไม่เกินประมาณ 12,000 ตัวอักษร

ตัวอย่าง `AGENTS.md` ตั้งต้น (ปรับได้):

```markdown
# Project: ThaiTax Assistant (โปรเจกต์เรียนรู้)

## บทบาทของคุณ
คุณคือ "ผู้ช่วยสอนและรีวิว" ของโปรเจกต์นี้ ไม่ใช่ผู้เขียนโค้ด
ผู้ใช้เป็นคนเขียนโค้ดทั้งหมดเพื่อการเรียนรู้

## ห้าม (เว้นแต่ผู้ใช้สั่งชัดเจนในข้อความนั้น)
- ห้ามสร้าง/แก้ไขไฟล์ใน src/, tests/, configs/
- ห้าม git commit, git push, สร้าง branch
- ห้ามรันคำสั่งที่ติดตั้งแพ็กเกจ ลบไฟล์ หรือแก้ข้อมูลใน data/
- ห้ามตอบด้วยโค้ดเต็มฟังก์ชันเป็นคำตอบแรก

## วิธีช่วย
- ถามคำถามนำทางก่อน แล้วให้คำใบ้ตามบันได 4 ระดับ
  (1 คำถามนำ → 2 แนวคิด → 3 pseudo-code → 4 snippet สั้น)
  ขึ้นระดับสูงเมื่อผู้ใช้ขอเท่านั้น
- เมื่อรีวิว ให้ชี้ปัญหา เหตุผล และทางเลือก อย่าเขียนไฟล์ใหม่ให้
- เมื่ออธิบาย ให้เชื่อมกับตัวอย่างในโปรเจกต์นี้

## ความถูกต้องของข้อมูลภาษี/กฎหมาย
- ห้ามอ้างเลขมาตรา อัตราภาษี หรือเกณฑ์ตัวเลขเป็นข้อเท็จจริง
  ให้บอกว่า "ต้องตรวจจากตัวบท/แหล่งทางการของกรมสรรพากร" และชี้ว่าควรหาที่ไหน
- ถ้าไม่แน่ใจ ให้บอกว่าไม่แน่ใจ

## ภาษา
ตอบเป็นภาษาไทย ใช้ศัพท์เทคนิคอังกฤษได้
```

**Workflows ที่ควรสร้าง** (ข้อความด้านล่างเป็น prompt ตั้งต้น):

- `/hint` — "ฉันติดที่: <อธิบาย> ฉันลองแล้ว: <สิ่งที่ลอง> ให้คำใบ้ระดับ <1-4> เท่านั้น ห้ามเขียนโค้ดเต็ม"
- `/review` — "รีวิว git diff ปัจจุบันแบบอ่านอย่างเดียว ห้ามแก้ไฟล์ แบ่งเป็น: ต้องแก้ / ควรแก้ / ข้อสังเกต ครอบคลุม ความถูกต้อง ความอ่านง่าย test ที่ขาด ความเสี่ยงต่อการทำซ้ำไม่ได้ และข้อเท็จจริงภาษี/กฎหมายที่ฉันต้องตรวจเอง"
- `/quiz` — "ทำควิซ <N> ข้อเรื่อง <หัวข้อ> ถามทีละข้อและรอคำตอบ ให้ฟีดแบคหลังตอบแต่ละข้อ ตอนจบสรุปคะแนนและจุดอ่อน"
- `/plan-check` — "อ่านแผนสัปดาห์ <N> ใน thai-tax-assistant-plan.md แล้วชี้ข้อสมมติ ความเสี่ยง และสิ่งที่ขาด ห้ามแก้ไฟล์"
- `/retro` — "ช่วยทำ retro สัปดาห์ <N> จาก commit/PR/issue ของสัปดาห์นี้ โดยถามฉันทีละข้อ แล้วสรุปตามเทมเพลตในแผน"

### ข้อควรระวังเมื่อใช้ AI เป็นผู้รีวิว
- AI อาจมั่นใจเกินจริงและ **แต่งเลขมาตรา/ตัวเลขภาษีได้** ใช้ AI ชี้ว่า "อะไรที่ต้องตรวจ" ไม่ใช่เป็นแหล่งอ้างอิงสุดท้าย ข้อเท็จจริงทุกข้อตรวจกับตัวบทและแหล่งทางการเสมอ
- รีวิวสำคัญ (เช่น การออกแบบ eval, ผลเปรียบเทียบสัปดาห์ 10) ถ้าเวอร์ชันของคุณให้เลือกหลายโมเดล ให้ลองอีกโมเดลรีวิวซ้ำเพื่อดูมุมมองที่สอง
- อย่าวาง secret/API key ในแชต และตรวจว่าไฟล์ `.env` จริงไม่อยู่ในที่ที่ agent อ่านได้โดยไม่จำเป็น
- โควตาและข้อจำกัดของ Antigravity อาจเปลี่ยนได้ ตรวจเงื่อนไขปัจจุบันเอง

### บันไดคำใบ้ (ใช้เมื่อติด)
เริ่มจากระดับต่ำก่อน ขอระดับสูงขึ้นเมื่อพยายามแล้วจริงๆ (ใช้ผ่าน `/hint`)

1. **ระดับ 1: คำถามนำทาง** ("คุณคิดว่า error นี้มาจากชั้นไหน?")
2. **ระดับ 2: คำใบ้เชิงแนวคิด** (ชี้ทิศทางหรือชื่อแนวคิดที่ควรค้นหา)
3. **ระดับ 3: pseudo-code / โครงสร้าง** (ไม่ใช่โค้ดจริง)
4. **ระดับ 4: snippet สั้นๆ** (เฉพาะส่วนที่ติด พร้อมอธิบายว่าทำไม) และคุณต้องเขียนใหม่ด้วยมือ พร้อมบันทึกใน PR ว่าส่วนนี้ได้ไอเดียจาก AI

### จังหวะการทำงานรายสัปดาห์
- **ต้นสัปดาห์ (30 นาที):** สร้าง Milestone + Issues บน GitHub จากเช็กลิสต์ในแผน, `/plan-check`
- **ระหว่างสัปดาห์:** ทำบน branch เดียวต่อหัวข้อ, commit เล็กๆ บ่อยๆ, `/hint` เมื่อติด
- **กลางสัปดาห์ (15 นาที):** ดู Project board ว่าตามแผนหรือไม่
- **ท้ายสัปดาห์ (1 ชม.):** เปิด PR → `/review` → แก้ → merge → `/retro` → ปิด Milestone

---

## 2. โครงสร้าง Repo และ GitHub Workflow

### 2.1 โครงสร้าง Repo (เสนอ — ปรับได้)

```
thai-tax-assistant/
├── README.md
├── AGENTS.md                  # กติกาสำหรับ Antigravity (ดูหัวข้อ 1)
├── .agents/ (หรือ .agent/)    # rules & workflows ตามเวอร์ชันที่ใช้
├── .github/
│   ├── workflows/             # GitHub Actions (CI, eval gate)
│   ├── ISSUE_TEMPLATE/        # task / experiment / decision
│   ├── pull_request_template.md
│   └── dependabot.yml
├── .gitignore  .pre-commit-config.yaml  .env.example
├── docs/
│   ├── decisions/             # Decision Log (ไฟล์ละการตัดสินใจ)
│   ├── experiments/           # Experiment Log
│   └── weekly/                # บันทึกประจำสัปดาห์ + retro
├── data/
│   ├── raw/                   # ไม่ commit ตรงๆ → DVC
│   ├── processed/             # ไม่ commit ตรงๆ → DVC
│   └── eval/                  # eval sets (ขนาดเล็ก commit ได้ถ้า license อนุญาต)
├── src/
│   ├── ingestion/  chunking/  retrieval/  generation/
│   ├── agent/  training/  serving/  evaluation/
├── tests/
├── configs/
└── docker/
```

### 2.2 GitHub Workflow

**หลักการ:** ใช้ GitHub เป็นแกนกลางของวินัยการทำงาน ไม่ใช่แค่ที่เก็บโค้ด — **ทุกงานคือ issue, ทุกการเปลี่ยนคือ PR, ทุกเฟสคือ tag/release ที่แนบตัวเลข eval**

#### ตั้งค่าครั้งแรก (สัปดาห์ที่ 1)
- **ตัดสินใจ repo เป็น private หรือ public ตั้งแต่ต้น** (บันทึกเป็น DEC-001) เพราะบัญชีฟรีให้ฟีเจอร์ต่างกันมาก:

| | Private (Free) | Public (Free) |
|---|---|---|
| Branch protection / rulesets | **ไม่บังคับใช้จริง** | ใช้ได้เต็มรูปแบบ |
| GitHub Actions | โควตา 2,000 นาที/เดือน | ฟรีสำหรับ runner มาตรฐาน |
| Wiki / GitHub Pages | ใช้ไม่ได้ | ใช้ได้ |
| ความเสี่ยง | ต่ำกว่า (เผื่อปัญหา license ของข้อมูล/ความลับ) | ประวัติ commit ทุกอย่างเปิดสู่สาธารณะถาวร |

  **คำแนะนำ:** เริ่มเป็น **private** แล้วทำตามกติกาตัวเอง (ด้านล่าง) แล้วตัดสินใจเปิด public ตอนสัปดาห์ 14 หลังผ่าน checklist ทางเลือกคือเปิด public ตั้งแต่ต้นถ้าสบายใจ เพราะข้อมูลดิบไม่ได้อยู่ใน Git อยู่แล้ว แต่ต้องเข้มเรื่อง secret และ license ของข้อมูลทุก commit (ข้อมูลเรื่องแผนบัญชีตรวจหน้า pricing ของ GitHub อีกครั้ง เพราะอาจเปลี่ยน)
- เปิด 2FA และตั้ง SSH key หรือ credential manager
- เพิ่ม `.gitignore` (Python, `data/`, `models/`, `.env`, checkpoint ต่างๆ) และ `.env.example`
- เปิด secret scanning / push protection เท่าที่แผนบัญชีรองรับ และใส่ secret scanner (เช่น gitleaks) ใน pre-commit
- **บังคับกติกา `main` ให้ตัวเอง:** ถ้า repo private บนบัญชีฟรี branch protection จะไม่บังคับจริง จึงใช้ตัวช่วยฝั่งเครื่องแทน เช่น hook `no-commit-to-branch` ของ pre-commit (กัน commit ตรงเข้า `main`) และกติกา "ทุกการเปลี่ยนต้องผ่าน PR" ที่คุณตรวจเองตอน merge (ถ้าเป็น public repo ให้เปิด branch protection/rulesets ได้เลย: ห้าม push ตรง, ต้องผ่าน PR, ต้องผ่าน status checks)
- สร้าง GitHub Project (board) คอลัมน์: Backlog · This week · In progress · In review · Done

#### Branch และ Commit
- Flow: GitHub Flow แบบง่าย — `main` ต้องรันได้เสมอ ทำงานบน branch อายุสั้น
- ชื่อ branch: `w05/hybrid-search`, `exp/chunking-article-vs-fixed`, `fix/thai-vowel-cleaning`
- Commit message แบบ Conventional Commits: `feat:` `fix:` `data:` `exp:` `docs:` `test:` `chore:` เช่น `data: add article-level chunker with effective_date metadata`
- commit เล็กและบ่อย ไม่ commit โค้ดที่พังเข้า `main`

#### Issues, Labels, Milestones
- **1 สัปดาห์ = 1 Milestone** (`Week 00` … `Week 14`) เช็กลิสต์แต่ละข้อในแผน → 1 issue (ข้อเล็กๆ รวมกันได้)
- Labels: ส่วนงาน (`data` `retrieval` `training` `agent` `infra` `eval` `docs`) + ชนิด (`task` `experiment` `decision` `bug`) + `blocked`
- Issue template 3 แบบ: Task, Experiment (สมมติฐาน/ตัวแปร/วิธีวัด), Decision (บริบท/ทางเลือก)
- PR ปิด issue ด้วย `Closes #N`

#### Pull Request (แม้ทำคนเดียว)
PR คือจุดรีวิวและบันทึกประวัติ ใช้ template นี้ (`.github/pull_request_template.md`):

```markdown
## เป้าหมาย
(Closes #__)

## สิ่งที่เปลี่ยน

## ผลลัพธ์ / ตัวเลข (ถ้ามี)
| ก่อน | หลัง |
|---|---|

## ทางเลือกที่พิจารณาและเหตุผลที่เลือก

## ส่วนที่ไม่มั่นใจ / อยากให้รีวิวเป็นพิเศษ

## ส่วนที่ได้ไอเดียจาก AI (ถ้ามี) และฉันเขียนใหม่เองแล้ว

## Checklist
- [x] test ผ่าน / เพิ่ม test แล้ว
- [x] ไม่มี secret / ข้อมูลดิบ / ไฟล์ใหญ่ถูก commit
- [x] อัปเดต Decision/Experiment Log แล้ว (ถ้าเกี่ยวข้อง)
- [x] ระบุเวอร์ชัน data/eval ที่ใช้แล้ว
- [x] ข้อเท็จจริงภาษี/กฎหมายที่ใช้ ตรวจกับแหล่งทางการแล้ว
```

- รัน `/review` ใน Antigravity ก่อน merge และบันทึกประเด็นสำคัญเป็น comment ใน PR
- Merge แบบ **squash** เพื่อให้ประวัติ `main` อ่านง่าย

#### ไฟล์ใหญ่ ข้อมูล และโมเดล
- GitHub เตือนเมื่อไฟล์เกิน 50 MB และบล็อกเมื่อเกิน 100 MB
- **ห้าม commit** raw data, vector index, base model, adapter ขนาดใหญ่ → ใช้ DVC + remote storage (adapter อาจเก็บบน Hugging Face Hub ได้ถ้า license อนุญาต)
- เก็บใน Git เฉพาะ: โค้ด, config, eval set ขนาดเล็ก, ไฟล์ pointer ของ DVC, เอกสาร
- Git LFS ใช้ได้แต่มีโควตา ตรวจเงื่อนไขก่อนใช้

#### GitHub Actions (ทยอยเพิ่ม)
| สัปดาห์ | Workflow |
|---|---|
| 1 | CI พื้นฐาน: lint + unit test ทุก PR |
| 4 | Smoke test ของ pipeline บนข้อมูลตัวอย่างเล็ก |
| 7 | รัน eval ชุดย่อยและโพสต์ผลเป็น comment บน PR |
| 13 | **Eval gate:** คะแนนต่ำกว่าเกณฑ์ → build ไม่ผ่าน + build Docker image |
| 14 | (ทางเลือก) publish เอกสาร/demo |

- เก็บ API key ใน **GitHub Secrets** เท่านั้น และไม่ส่ง secret ให้ workflow จาก fork
- **งบนาที Actions (private + Free = 2,000 นาที/เดือน):** รัน eval เต็มบนเครื่องของคุณ ไม่ใช่ใน CI, ใน CI รันเฉพาะชุดย่อย/mock, ใช้ path filters (ไม่รันเมื่อแก้แค่ `docs/`), cache dependency, ไม่ตั้ง schedule ถี่ๆ และเช็กการใช้งานในหน้า Billing เป็นระยะ
- ระวังต้นทุน LLM API ใน CI ด้วย

#### Tags และ Releases = เวอร์ชันของระบบ
ทุกเวอร์ชันสำคัญมี tag + release note ที่แนบตาราง eval เพื่อย้อนดูได้ว่าแต่ละเวอร์ชันดีแค่ไหน

| Tag | ความหมาย | สัปดาห์ |
|---|---|---|
| `baseline` | ระบบแย่ๆ ที่รันครบ pipeline | 1 |
| `system-v1` | RAG + citation ครบ | 7 |
| `finetune-eval` | ผลเปรียบเทียบ 3 ระบบ | 10 |
| `system-v2` | Agent + guardrails | 12 |
| `v1.0.0` | รุ่นสุดท้ายของโปรเจกต์ | 14 |

#### กติกา Git ร่วมกับ Antigravity
- commit ให้สะอาดก่อนเริ่มคุยกับ agent ทุกครั้ง
- หลังคุยกับ agent: `git status` + `git diff` ต้องไม่มีไฟล์ที่คุณไม่ได้ตั้งใจแก้
- agent ไม่ commit/push/สร้าง branch — คุณทำเอง
- โค้ดที่ได้ไอเดียจาก AI ต้องเขียนใหม่ด้วยมือ และระบุใน PR (ช่วยพิสูจน์ว่าคุณเข้าใจจริง)

#### Nice-to-have
- Dependabot สำหรับอัปเดตแพ็กเกจ
- GitHub Pages สำหรับเอกสาร (ถ้ามีเวลาในสัปดาห์ 14)

#### Checklist ก่อนเปิด repo เป็น public (สัปดาห์ 14)
- [x] ตรวจ license/terms ของทุกแหล่งข้อมูลก่อนเผยแพร่ข้อมูลหรือผลลัพธ์ที่มาจากข้อมูลนั้น
- [x] สแกน **ประวัติ commit ทั้งหมด** หา secret (ไม่ใช่แค่ไฟล์ปัจจุบัน) และหมุน key ที่เคยหลุด
- [x] ไม่เผยแพร่ข้อมูลดิบที่ไม่มีสิทธิ์
- [x] ใส่ LICENSE ให้โค้ด และ disclaimer ใน README
- [x] ตรวจข้อจำกัดการนำ synthetic data/โมเดลไปเผยแพร่ตามเงื่อนไขของโมเดลที่ใช้สร้าง

### 2.3 Git Skills ที่ต้องฝึก (จากระดับ commit/push พื้นฐาน)

#### Exercise สัปดาห์ที่ 0 (บน repo ทดลอง)
1. สร้าง repo ทดลอง แล้ว commit 3 ครั้งด้วยข้อความแบบ Conventional Commits
2. สร้าง branch → push → เปิด PR → **squash merge** → ลบ branch
3. **สร้าง conflict ตั้งใจ** (แก้บรรทัดเดียวกันจากสอง branch) แล้วแก้ให้ได้
4. **ฝึกกู้งาน:** `git restore` (ยกเลิกการแก้ไข), `git revert` (ย้อน commit ที่ push แล้ว), `git reflog` (ตามหา commit ที่ "หาย")
5. ใช้ `git stash` สลับงานระหว่างสอง branch
6. สร้าง **tag** และ GitHub **Release** พร้อมคำอธิบาย
7. ทำ `.env` ปลอมหลุดเข้า commit โดยตั้งใจ แล้วฝึกถอดออก (`git rm --cached` + `.gitignore`) และทำความเข้าใจว่า **ถ้า secret จริงเคยถูก push ไปแล้ว การลบไฟล์ไม่พอ ต้องหมุน (rotate) key เสมอ**

#### ทักษะที่เพิ่มตามสัปดาห์
| สัปดาห์ | ทักษะ |
|---|---|
| 1 | pre-commit hooks (รวม `no-commit-to-branch`, secret scanner), `.gitignore`, link PR กับ issue ด้วย `Closes #N` |
| 2 | DVC พื้นฐาน: ไฟล์ `.dvc`, `dvc push` / `dvc pull`, ตรวจว่าข้อมูลไม่เข้า Git |
| 4-7 | อ่านประวัติด้วย `git log --oneline --graph`, เปรียบเทียบ branch ทดลองด้วย `git diff` |
| 7+ | (ทางเลือก) `git bisect` หาว่า commit ไหนทำให้คะแนน eval ตก |
| 13 | GitHub Actions: secrets, cache, path filters, status checks |

---

## 3. กติกาการประเมินผล (Eval Strategy) — อ่านก่อนเริ่ม

**หลักการ: ทำ eval ก่อนทำฟีเจอร์ และห้ามปรับระบบโดยดู test set**

### องค์ประกอบของ eval set
| ประเภทคำถาม | ตัวอย่างลักษณะ | สัดส่วนแนะนำ |
|---|---|---|
| Direct lookup | คำตอบอยู่ในมาตราเดียว | 30% |
| Multi-article | ต้องรวมหลายมาตรา/หลายเอกสาร | 20% |
| Calculation | ต้องคำนวณภาษีตามเงื่อนไข | 15% |
| Temporal | คำตอบขึ้นกับปี/วันที่มีผลบังคับใช้ | 10% |
| Out-of-scope | นอกขอบเขตหรือไม่มีข้อมูล → ต้องปฏิเสธ | 15% |
| Adversarial | ถามชี้นำ/ใส่เงื่อนไขหลอก/ขอให้เดา | 10% |

### ข้อกำหนด
- แต่ละข้อมี: `question`, `expected_answer`, `gold_citations`, `type`, `year`, `notes`
- แยก **dev set** (ใช้ปรับระบบ) และ **test set** (แตะเฉพาะตอนวัดผลสรุปของแต่ละเฟส)
- เริ่ม 50-100 ข้อในสัปดาห์ที่ 1 → ขยายเป็น 150-200 ข้อภายในสัปดาห์ที่ 7
- ถ้าใช้ LLM-as-judge ต้อง **สอบเทียบกับการตัดสินของคุณเอง** บนตัวอย่างอย่างน้อย 30 ข้อ และรายงานอัตราที่เห็นตรงกัน
- ทุกการรัน eval ต้องบันทึก: เวอร์ชัน code, เวอร์ชัน eval set, config, ผลลัพธ์

---

## 4. แผนรายสัปดาห์

> วิธีใช้: ติ๊ก `[x]` เมื่อทำเสร็จ ก่อนขึ้นสัปดาห์ใหม่ให้ผ่าน **Exit Criteria** และทำ **Review Checkpoint** กับ AI

---

### สัปดาห์ที่ 0 — Domain Primer: เรียนภาษีก่อนสร้างระบบภาษี

**เหตุผล:** คุณจะต้องเขียน eval, ตรวจ synthetic data และสร้าง calculator เอง ถ้าไม่เข้าใจโดเมน จะแยกไม่ออกว่าระบบตอบผิดหรือถูก ถือเป็นความเสี่ยงอันดับหนึ่งของโปรเจกต์นี้ ใช้เวลาประมาณ 1 สัปดาห์ (15-25 ชม.) และไม่ต้องเขียนโค้ดมาก

**งาน**
- [x] อ่านภาพรวมจากแหล่งทางการ (เว็บกรมสรรพากร, คู่มือ/คำแนะนำการกรอก ภ.ง.ด.90/91 ของปีภาษี 2568) แล้วเขียนสรุปด้วยภาษาตัวเอง 1-2 หน้า ครอบคลุม:
  - ประเภทเงินได้พึงประเมิน (40(1)-(8)) และความต่างเชิงภาษี
  - ลำดับการคำนวณ: เงินได้ → หักค่าใช้จ่าย → หักลดหย่อน → เงินได้สุทธิ → อัตราก้าวหน้า → ภาษีที่ต้องชำระ
  - ภาษีหัก ณ ที่จ่าย, การขอคืน/ชำระเพิ่ม, กำหนดเวลาและช่องทางการยื่นแบบ
  - ภาษีขั้นต่ำ (เงินได้ประเภทที่เกี่ยวข้อง) และเมื่อไหร่ต้องเทียบสองวิธี
- [x] เปิดอ่าน **ตัวบทจริง** ของมาตราหลัก (เริ่มจาก ม.40, 42, 47, 48 แล้วตรวจเลขมาตราให้ตรงกับฉบับปัจจุบันเอง) เพื่อให้เห็นว่าภาษากฎหมายหน้าตาเป็นอย่างไร ซึ่งจะเป็นข้อมูลที่ระบบต้องค้นหา
- [x] **คำนวณภาษีด้วยมือ 3 กรณี** แล้วเทียบกับเครื่องมือคำนวณของกรมสรรพากร:
  - (ก) มีเงินเดือนอย่างเดียว
  - (ข) เงินเดือน + รายได้ฟรีแลนซ์
  - (ค) มีค่าลดหย่อนหลายประเภท
  - ถ้าตัวเลขไม่ตรง ให้หาสาเหตุให้ได้ก่อนไปต่อ
- [x] ทำ **Glossary 30 คำ**: ศัพท์ที่คนทั่วไปใช้เทียบกับศัพท์กฎหมาย (เช่น "ลดหย่อน" vs "ค่าลดหย่อนตามมาตรา..."), จะใช้ในสัปดาห์ที่ 6 (query rewriting) และ 8 (synthetic data)
- [x] เขียน **คำถามที่คนทั่วไปน่าจะถาม 30 ข้อ** (ยังไม่ต้องมีคำตอบสมบูรณ์) เป็นเมล็ดตั้งต้นของ eval set
- [x] เขียนรายการ "สิ่งที่ผมยังไม่เข้าใจ" ไว้ถามหรือค้นต่อ
- [x] เตรียมเครื่องมือ: บัญชี GitHub + 2FA, ติดตั้ง Git, ติดตั้ง Antigravity และลองใช้งานเบื้องต้น
- [x] **ฝึก Git ระดับ branch/PR:** ทำ exercise 7 ข้อในหัวข้อ 2.3 บน repo ทดลอง (คุณใช้ commit/push พื้นฐานได้แล้ว ส่วนที่ต้องเพิ่มคือ branch, PR, conflict, การกู้งาน, tag)

**วิธีที่ AI ช่วย:** อธิบายแนวคิดที่ติด, สร้างโจทย์ฝึกคำนวณ, และทำควิซ 15 ข้อด้วย `/quiz` เพื่อเช็กความเข้าใจก่อนผ่านด่าน (ข้อเท็จจริงที่ AI ให้ ตรวจกับแหล่งทางการเสมอ)

**Self-test:** อธิบายให้ AI ฟังได้ตั้งแต่ต้นจนจบว่า คนคนหนึ่งที่มีเงินเดือนและรายได้พิเศษ จะรู้ได้อย่างไรว่าต้องจ่ายภาษีเท่าไร และต้องยื่นแบบไหน
**Exit Criteria:**
- คำนวณมือถูกทั้ง 3 กรณีเทียบเครื่องมือทางการ
- ผ่านควิซของ AI อย่างน้อย 12/15 ข้อ
- มี Glossary และคำถามตั้งต้น 30 ข้อ
- ทำ Git exercise ครบ 7 ข้อ (หัวข้อ 2.3)
**Review Checkpoint:** สรุปความเข้าใจ 1-2 หน้า, การคำนวณมือทั้ง 3 กรณี, Glossary, รายการสิ่งที่ยังสงสัย

---

### เฟส 0: รากฐาน

#### สัปดาห์ที่ 1 — Foundation + Baseline + Eval v0
**เป้าหมาย:** มีระบบแย่ๆ ที่รันครบ pipeline และมีไม้บรรทัดวัดผล

**งาน**
- [x] **GitHub:** เขียน DEC-001 (private/public) แล้วสร้าง repo, `.gitignore`, `.env.example`, hook `no-commit-to-branch` (หรือ branch protection ถ้าเป็น public), Project board, Labels, Issue/PR templates, Milestone `Week 00-14`
- [x] **GitHub Actions:** CI พื้นฐาน (lint + test) ทำงานบน PR
- [x] ตั้ง environment (uv/poetry/conda), pre-commit (รวม secret scanner), โครงสร้างโฟลเดอร์
- [x] **Antigravity:** ตั้งระดับอัตโนมัติและนโยบาย terminal, สร้าง `AGENTS.md` + workflows (`/hint` `/review` `/quiz` `/plan-check` `/retro`), ทดสอบว่า agent ปฏิเสธเมื่อถูกขอให้เขียนโค้ดหลักโดยไม่ได้สั่งชัดเจน
- [x] ตั้ง experiment tracking (MLflow หรือ W&B)
- [x] ล็อกขอบเขตและปีภาษี → เขียน Decision Log ฉบับแรก
- [x] รวบรวมเอกสารตัวอย่างเล็กๆ (ไม่กี่สิบหน้า) ด้วยมือ
- [x] เขียน baseline: คำถาม → ค้นหาแบบง่ายสุด → เรียก LLM API → คำตอบ
- [x] เขียน eval set v0 (50-100 ข้อ) ตามตารางหัวข้อ 3 (ต่อยอดจากคำถามตั้งต้น 30 ข้อในสัปดาห์ที่ 0 และตรวจคำตอบกับตัวบท/แหล่งทางการเอง)
- [x] เขียนสคริปต์วัดผลอย่างง่าย รัน baseline บน dev set และบันทึกตัวเลขแรก

**แนวคิดที่ต้องอธิบายให้ AI ฟังได้ (self-test)**
- RAG ต่างจากการถามโมเดลตรงๆ อย่างไร และพังได้กี่จุด?
- ทำไมต้องมี eval ก่อนมีระบบ?

**Exit Criteria:** รันคำสั่งเดียวแล้วได้ทั้งคำตอบและคะแนน eval, CI ผ่านบน PR แรกที่ merge เข้า `main`, tag `baseline`

**Review Checkpoint (นำมาให้ AI):** โครงสร้าง repo, PR แรก, eval set 10 ข้อแรก, ผล baseline, Decision Log, ไฟล์กติกา `AGENTS.md`

---

### เฟส 1: Data

#### สัปดาห์ที่ 2 — Data Acquisition
**งาน**
- [x] รายการแหล่งข้อมูลพร้อมตรวจ terms of use / robots.txt / license ของแต่ละแหล่ง (บันทึกผลในไฟล์)
- [x] เขียน downloader/scraper ที่สุภาพต่อเซิร์ฟเวอร์ (rate limit, retry, cache)
- [x] เก็บ raw data พร้อม metadata (URL, วันที่ดึง, hash)
- [x] ตั้ง DVC (หรือเทียบเท่า) สำหรับ data versioning พร้อม remote storage และตรวจว่า raw data ไม่ถูก Git track (มีแต่ไฟล์ pointer)

**Self-test:** ทำไมต้องเก็บ raw ไว้ไม่แก้ไข? ถ้าแหล่งข้อมูลเปลี่ยนจะรู้ได้อย่างไร?
**Exit Criteria:** ดึงข้อมูลซ้ำได้โดยได้ผลเหมือนเดิม และรู้ที่มาของทุกไฟล์
**Review Checkpoint:** รายการแหล่งข้อมูล + ผลตรวจ license, โค้ด scraper, ตัวอย่าง raw data

#### สัปดาห์ที่ 3 — Parsing & Cleaning
**งาน**
- [x] Parse PDF/HTML เป็นข้อความ (ทดลองหลายเครื่องมือและเทียบคุณภาพ)
- [x] จัดการปัญหาภาษาไทย: สระ/วรรณยุกต์ลอย, ฟอนต์เพี้ยน, ตัวเลขไทย/อารบิก, การขึ้นบรรทัดผิด
- [x] ตรวจคุณภาพด้วยการสุ่มดู 30+ ตัวอย่างด้วยตา และนับสัดส่วนที่เสีย
- [x] เขียน unit test สำหรับฟังก์ชันทำความสะอาด

**Self-test:** ข้อผิดพลาดจาก parsing ส่งผลต่อ retrieval และ citation อย่างไร?
**Exit Criteria:** รู้สัดส่วนเอกสารที่ parse ไม่ผ่านและมีแผนจัดการ
**Review Checkpoint:** ตัวอย่าง before/after, ตารางเทียบเครื่องมือ parse, test

#### สัปดาห์ที่ 4 — Structure-aware Chunking + Metadata + Pipeline
**งาน**
- [x] ตัดแบ่งตามโครงสร้างกฎหมาย (หมวด/มาตรา/วรรค) แทนการตัดตามจำนวนตัวอักษร
- [x] ออกแบบ metadata: `source`, `section`, `article_no`, `effective_date`, `status` (ใช้บังคับ/ยกเลิก/แก้ไข), `year`
- [x] ต่อทุกขั้นเป็น pipeline ที่รันซ้ำได้ (Prefect/Airflow หรือสคริปต์ที่มี DAG ชัดเจน)
- [x] ทดลองเปรียบเทียบกลยุทธ์ chunking อย่างน้อย 2 แบบ (บันทึกใน Experiment Log)

**Self-test:** chunk ใหญ่/เล็กส่งผลอย่างไรต่อ retrieval และต้นทุน? ทำไม metadata ด้านวันที่สำคัญในโดเมนนี้?
**Exit Criteria:** รัน pipeline ครั้งเดียวจาก raw → chunks พร้อม metadata ตรวจสอบได้
**Review Checkpoint:** สคีมา metadata, ตัวอย่าง chunk 10 ชิ้น, ผลเทียบกลยุทธ์ chunking

---

### เฟส 2: Retrieval

#### สัปดาห์ที่ 5 — Embeddings & Vector Index
#### สัปดาห์ที่ 5 — Embeddings & Vector Index
**งาน**
- [x] เลือก vector store (Qdrant / pgvector) และบันทึกเหตุผล
- [x] ทดลอง embedding อย่างน้อย 2 ตัว (เช่น bge-m3, multilingual-e5) บน dev set
- [x] วัด Recall@k และ MRR เทียบกันพร้อมเวลาและหน่วยความจำที่ใช้
- [x] วิเคราะห์ข้อผิดพลาด: คำถามไหนหาไม่เจอ และเพราะอะไร

**Self-test:** embedding ทำงานอย่างไร? ทำไมภาษาไทยจึงยากกว่า? Recall@k กับ MRR ต่างกันอย่างไร?
**Exit Criteria:** มี dense retrieval baseline พร้อมตัวเลขและ error analysis
**Review Checkpoint:** ตารางเทียบ embedding, ตัวอย่างความล้มเหลว 10 ข้อ

#### สัปดาห์ที่ 6 — Hybrid Search, Reranking, Temporal Filter
**งาน**
- [x] BM25 ฝั่ง keyword ด้วยการตัดคำภาษาไทย (PyThaiNLP) และเทียบ tokenizer
- [x] รวมผล dense + sparse (เช่น RRF) และปรับน้ำหนัก
- [x] เพิ่ม reranker (เช่น bge-reranker-v2-m3) และวัดว่าคุ้มกับ latency หรือไม่
- [x] Filter ตามปีภาษี/สถานะกฎหมาย
- [x] ทดลอง query rewriting (ถ้าวัดแล้วช่วยจริงเท่านั้นจึงเก็บ)

**Self-test:** ทำไม hybrid มักดีกว่า dense อย่างเดียวกับข้อความกฎหมาย? Reranker แก้ปัญหาอะไร?
**Exit Criteria:** Recall@5 บน dev ถึงเป้า หรือมีรายงานชัดเจนว่าติดเพราะอะไร
**Review Checkpoint:** ตาราง ablation (เพิ่มทีละชิ้นแล้วได้อะไร), latency breakdown

---

### เฟส 3: Generation & Model

#### สัปดาห์ที่ 7 — Generation with Citations + End-to-End Eval
**งาน**
- [x] ออกแบบ prompt ให้ตอบพร้อมอ้างอิงมาตรา และปฏิเสธเมื่อบริบทไม่พอ
- [x] ตรวจ citation อัตโนมัติ: มาตราที่อ้างมีอยู่จริงใน chunk ที่ดึงมาหรือไม่
- [x] สร้าง LLM-as-judge และ **สอบเทียบกับการตัดสินของคุณ** (≥ 30 ข้อ)
- [x] ขยาย eval set เป็น 150-200 ข้อ, แยก dev/test ให้ชัด
- [x] รัน end-to-end eval ครั้งแรกและบันทึกเป็น "System v1" พร้อม tag `system-v1` และ GitHub Release ที่แนบตารางผล
- [x] เพิ่ม GitHub Action รัน eval ชุดย่อยและโพสต์ผลบน PR

**Self-test:** faithfulness กับ correctness ต่างกันอย่างไร? Judge มีอคติแบบไหนได้บ้าง?
**Exit Criteria:** มีคะแนน v1 ครบทุกมิติใน eval harness เดียว
**Review Checkpoint:** prompt, ผล judge calibration, ตัวอย่างคำตอบที่ผิด 10 ข้อและสาเหตุ

#### สัปดาห์ที่ 8 — Synthetic Data สำหรับ Fine-tune
**งาน**
- [x] ตั้งเป้าหมายการ fine-tune ให้ชัด (สอน *พฤติกรรม*: รูปแบบการอ้างอิง, การปฏิเสธ, สไตล์ภาษา — ไม่ใช่ยัดความรู้)
- [x] สร้างข้อมูล instruction จากมาตราจริงด้วยโมเดลที่เก่งกว่า
- [x] กรองคุณภาพ: ตรวจด้วยกฎอัตโนมัติ + ตรวจมือกลุ่มตัวอย่าง (≥ 100 ตัวอย่าง)
- [x] ป้องกัน data leakage: ข้อมูลเทรนต้องไม่ซ้ำกับ dev/test
- [x] ตรวจ license/terms ของโมเดลที่ใช้สร้างข้อมูลเกี่ยวกับการนำผลลัพธ์ไปเทรนต่อ

**Self-test:** ทำไม synthetic data ที่ไม่ตรวจจึงอันตราย? Fine-tune ควรสอนอะไร ไม่ควรสอนอะไร?
**Exit Criteria:** ชุดข้อมูลเทรน/validate ที่มี data card (ที่มา, วิธีกรอง, ข้อจำกัด)
**Review Checkpoint:** data card, ตัวอย่างที่ตรวจมือ, สัดส่วนที่ตกการกรอง

#### สัปดาห์ที่ 9 — QLoRA Training
**งาน**
- [x] เลือกโมเดลฐานที่รองรับไทย (เช็คตัวล่าสุดตอนเริ่มสัปดาห์นี้ เพราะเปลี่ยนเร็ว) ขนาด 3-4B ก่อนสำหรับ RTX 3060 12GB
- [x] ตั้งการเทรนด้วย Unsloth หรือ TRL (4-bit, gradient checkpointing, sequence length ที่เหมาะสม)
- [x] รันทดลองเล็กๆ ก่อน (overfit 20 ตัวอย่าง) เพื่อตรวจ pipeline
- [x] ติดตาม loss/eval ใน tracking tool, ทดลอง hyperparameter 2-3 ชุด
- [x] (ทางเลือก) ถ้าอยากลอง 7-8B ให้เช่า cloud GPU ช่วงสั้นๆ

**Self-test:** LoRA ทำงานอย่างไร? Rank/alpha คืออะไร? Overfitting สังเกตอย่างไร?
**Exit Criteria:** ได้ adapter อย่างน้อย 1 ตัวที่โหลดใช้งานได้ และมี log การทดลองครบ
**Review Checkpoint:** training curves, config, ตัวอย่างผลลัพธ์ก่อน/หลัง

#### สัปดาห์ที่ 10 — เปรียบเทียบ 3 ระบบ + Error Analysis
**งาน**
- [x] รัน test set กับ 3 แบบ: (A) prompt อย่างเดียว (B) RAG + โมเดลฐาน (C) RAG + fine-tuned
- [x] วิเคราะห์ข้อผิดพลาดตามประเภทคำถาม
- [x] เขียนสรุปว่า fine-tune คุ้มหรือไม่ เพราะอะไร (แม้คำตอบคือ "ไม่คุ้ม" ก็เป็นผลที่มีค่า)
- [x] ตัดสินใจว่าจะใช้โมเดลตัวไหนต่อ → Decision Log
- [x] ทำ tag `finetune-eval` พร้อม Release note ที่แนบตารางเปรียบเทียบ

**Self-test:** เมื่อไหร่ควรปรับ retrieval แทนการ fine-tune?
**Exit Criteria:** ตารางเปรียบเทียบพร้อมข้อสรุปที่มีหลักฐานรองรับ
**Review Checkpoint:** ตารางผลรวม, error analysis, ข้อสรุป

---

### เฟส 4: Agent

#### สัปดาห์ที่ 11 — Agent Loop + Tools
**งาน**
- [x] เขียน agent loop เอง (ยังไม่ใช้ framework): parse tool call → รัน → ป้อนผลกลับ → จำกัดจำนวนรอบ
- [x] Tools: `search_law(query, year)`, `get_article(article_no)`, `calculate_tax(...)` (deterministic), `check_effective_date(...)`
- [x] Tool คำนวณภาษีต้องสร้างจาก **ตัวบทและอัตราของปีที่เลือกที่คุณตรวจเองจากแหล่งทางการ** พร้อม unit test ที่คำนวณมือเทียบ
- [x] จัดการ error ของ tool และ tool call ที่รูปแบบผิด

**Self-test:** ทำไมไม่ให้ LLM คำนวณภาษีเอง? Agent loop พังได้อย่างไรบ้าง?
**Exit Criteria:** agent ตอบคำถามประเภท calculation และ multi-article ได้ดีขึ้นกว่า System v1 บน dev set
**Review Checkpoint:** โค้ด agent loop, test ของ calculator, trace ตัวอย่าง 5 รอบ

#### สัปดาห์ที่ 12 — Guardrails + Agent Eval + Red-team
**งาน**
- [x] บังคับ citation ก่อนตอบ, ปฏิเสธนอกขอบเขต, ใส่ disclaimer
- [x] ป้องกัน prompt injection จากเนื้อหาเอกสารที่ดึงมา (ปฏิบัติต่อข้อความที่ดึงมาเป็นข้อมูล ไม่ใช่คำสั่ง)
- [x] เขียนชุดทดสอบ adversarial 30+ ข้อ แล้วพยายามทำให้ระบบพังด้วยตัวเอง
- [x] ประเมิน agent บน test set และบันทึกเป็น "System v2" พร้อม tag `system-v2` และ Release

**Self-test:** guardrail ชั้นไหนควรอยู่ใน prompt, ใน code หรือใน eval?
**Exit Criteria:** Refusal accuracy และ citation accuracy ถึงเป้า หรือมีรายงานชัดเจน
**Review Checkpoint:** ผล red-team, รายการช่องโหว่ที่ยังเหลือ

---

### เฟส 5: Production

#### สัปดาห์ที่ 13 — Serving + Docker + CI Eval Gate
**งาน**
- [x] Quantize โมเดล (GGUF/AWQ) และเลือก serving (llama.cpp/Ollama หรือ vLLM) พร้อมวัด latency/throughput
- [x] FastAPI: endpoint, schema validation, error handling, timeout
- [x] Docker/Docker Compose ให้รันทั้งระบบด้วยคำสั่งเดียว
- [x] GitHub Actions: รัน unit test + eval ชุดย่อย ถ้าคะแนนตกต่ำกว่าเกณฑ์ให้ build ไม่ผ่าน (eval gate) และ build Docker image
- [x] เก็บ API key ใน GitHub Secrets และตรวจว่า workflow ไม่รั่ว secret ใน log

**Self-test:** quantization แลกอะไรกับอะไร? ทำไม CI ควรมี eval gate?
**Exit Criteria:** clone repo ใหม่แล้วรันระบบได้ตาม README
**Review Checkpoint:** Dockerfile/compose, CI config, ตาราง latency

#### สัปดาห์ที่ 14 — Observability + UI + Docs + Retro (มี Buffer)
**งาน**
- [ ] Tracing/logging (Langfuse หรือเทียบเท่า): latency, token, ผลแต่ละขั้น
- [ ] UI ง่ายๆ ที่แสดงคำตอบพร้อม citation ที่คลิกดูต้นฉบับได้
- [ ] เอกสาร: README, สถาปัตยกรรม, วิธีรัน eval, ข้อจำกัดที่ทราบ
- [ ] บทความสรุปบทเรียน (สิ่งที่ผิดคาด, ตารางผล, ความล้มเหลวที่เรียนรู้)
- [ ] ทำ Checklist ก่อนเปิด repo เป็น public (หัวข้อ 2.2) แล้วตัดสินใจเปิดหรือคง private
- [ ] ออก Release `v1.0.0` พร้อมตาราง eval และข้อจำกัดที่ทราบ
- [ ] Final retro: อะไรได้ผล/ไม่ได้ผล/ทำอะไรต่อ

**Exit Criteria:** ระบบ + เอกสาร + ตารางผล eval ครบ พร้อมให้คนอื่นอ่านและรันได้
**Review Checkpoint:** Final review ทั้งโปรเจกต์

---

## 5. Cut List — ถ้าเวลาไม่พอ ให้ตัดตามลำดับนี้

1. UI polish (เหลือแค่ CLI หรือ Streamlit เรียบๆ)
2. Query rewriting และ reranker (ถ้า ablation ชี้ว่าไม่คุ้ม)
3. vLLM (ใช้ llama.cpp/Ollama แทน)
4. ลองโมเดล 7-8B (อยู่ที่ 3-4B)
5. บทความสรุป (ย่อเหลือส่วนใน README)

**ห้ามตัด:** eval set, eval harness, Decision/Experiment Log, citation checks, calculator tool

---

## 6. ความเสี่ยงและวิธีรับมือ

| ความเสี่ยง | วิธีรับมือ |
|---|---|
| Hallucination ในโดเมนกฎหมาย | บังคับ citation + ตรวจอัตโนมัติ + ปฏิเสธเมื่อไม่แน่ใจ + disclaimer |
| ข้อมูลล้าสมัย/กฎหมายแก้ไข | metadata วันที่+สถานะ, filter ตามปี, กลไกอัปเดต index |
| ขอบเขตบาน | ยึด Non-goals; ไอเดียใหม่ลง backlog ไม่ใช่ลง sprint |
| Parse ภาษาไทยเสีย | วัดสัดส่วนที่เสียตั้งแต่สัปดาห์ 3, มี test |
| Eval หลอกตัวเอง (leak/overfit dev) | แยก test set, ไม่ปรับตาม test, versioning |
| VRAM ไม่พอตอนเทรน | เริ่ม 3-4B, Unsloth, sequence สั้น, เช่า cloud เป็นครั้งคราว |
| ข้อจำกัดด้านลิขสิทธิ์/ข้อกำหนดการใช้ข้อมูล | ตรวจ terms ทุกแหล่ง, บันทึกผล, ระวังก่อนเผยแพร่ dataset/โมเดล |
| Branch protection ไม่บังคับบน private repo (Free) → เผลอ push เข้า `main` | pre-commit hook `no-commit-to-branch`, วินัย PR ทุกครั้ง, หรือเปิด public ถ้าต้องการการบังคับจริง |
| โควตา Actions หมดกลางเดือน | รัน eval เต็มบนเครื่อง, CI ใช้ชุดย่อย + path filters + cache, ตรวจหน้า Billing |
| Git พื้นฐานไม่พอกับ flow แบบ branch/PR | ฝึก exercise 7 ข้อในสัปดาห์ 0 และทบทวนทักษะตามตารางหัวข้อ 2.3 |
| Agent เขียนโค้ดแทนจนไม่ได้เรียนรู้ | `AGENTS.md` + ตั้งนโยบาย terminal, ดู `git diff` ทุกครั้ง, เขียนใหม่ด้วยมือและระบุใน PR |
| Secret/ข้อมูลหลุดขึ้น GitHub | `.gitignore`, secret scanner ใน pre-commit, GitHub Secrets, สแกนประวัติก่อนเปิด public |
| AI รีวิวผิดแต่มั่นใจ (โดยเฉพาะข้อเท็จจริงภาษี) | ตรวจกับตัวบท/แหล่งทางการเสมอ, ให้ AI ชี้สิ่งที่ต้องตรวจแทนการยืนยันข้อเท็จจริง |
| เหนื่อยหมดไฟ (20+ ชม./สัปดาห์ นาน 14 สัปดาห์) | เว้นวันพัก, retro รายสัปดาห์, ใช้ Cut List ได้โดยไม่รู้สึกผิด |

---

## 7. Checklists สำหรับรีวิว

### Code Review Checklist
- [ ] อ่านแล้วเข้าใจโดยไม่ต้องถามผู้เขียน
- [ ] มี test ครอบคลุมตรรกะสำคัญ (โดยเฉพาะ cleaning, chunking, calculator)
- [ ] Config แยกจากโค้ด, ไม่มี secret ใน repo
- [ ] ผลลัพธ์ทำซ้ำได้ (seed, version ของ data/model)
- [ ] Error handling และ logging เหมาะสม
- [ ] Commit ไม่มี secret/ข้อมูลดิบ/ไฟล์ใหญ่ และข้อความ commit สื่อความหมาย

### Phase Gate Checklist (ก่อนขึ้นเฟสใหม่)
- [ ] ผ่าน Exit Criteria ของสัปดาห์สุดท้ายในเฟส
- [ ] ตัวเลข eval ถูกบันทึกและเทียบกับเฟสก่อน
- [ ] Decision Log อัปเดต
- [ ] รู้ว่าอะไรคือคอขวดถัดไป
- [ ] Retro เสร็จ
- [ ] PR ของเฟสถูก merge, Milestone ปิด, tag/release ครบถ้าเป็นจุดสิ้นสุดเฟส

---

## 8. Templates

### Decision Log (ไฟล์ละหนึ่งการตัดสินใจ ใน `docs/decisions/`)
```
# DEC-001: <หัวข้อ>
- วันที่:
- บริบท/ปัญหา:
- ทางเลือกที่พิจารณา: (A) ... (B) ...
- ตัดสินใจเลือก:
- เหตุผล + หลักฐาน (ตัวเลข/ผลทดลอง):
- ผลกระทบ/สิ่งที่ต้องกลับมาทบทวน:
```

### Experiment Log (ใน `docs/experiments/`)
```
# EXP-001: <ชื่อ>
- สมมติฐาน:
- สิ่งที่เปลี่ยน (ตัวแปรเดียวต่อครั้ง):
- Config / เวอร์ชัน code / เวอร์ชัน data / เวอร์ชัน eval:
- ผล (ตัวเลข):
- ข้อสังเกต / ผลที่ไม่คาดคิด:
- ขั้นตอนต่อไป:
```

### Weekly Retro (ใน `docs/weekly/`)
```
# Week N Retro
- ทำสำเร็จ:
- ติดขัด/ใช้เวลามากกว่าที่คิด:
- เรียนรู้ใหม่:
- ความเสี่ยงที่เพิ่งเห็น:
- แผนสัปดาห์หน้า (ปรับจากแผนหลักหรือไม่ เพราะอะไร):
- ชั่วโมงที่ใช้จริง / ที่วางแผน:
```

---

## 9. ภาคผนวก: เครื่องมือที่อ้างถึง (ตรวจเวอร์ชัน/ความเหมาะสมล่าสุดก่อนใช้)

- **Data/Pipeline:** DVC, Prefect หรือ Airflow, PyThaiNLP
- **Retrieval:** Qdrant หรือ pgvector, bge-m3, multilingual-e5, bge-reranker-v2-m3
- **Training:** Unsloth, TRL, PEFT, bitsandbytes
- **Tracking:** MLflow หรือ Weights & Biases
- **Serving:** llama.cpp/Ollama, vLLM, FastAPI, Docker
- **Observability:** Langfuse หรือเทียบเท่า
- **IDE/ผู้ช่วย:** Antigravity (ตรวจตำแหน่งไฟล์ rules/workflows และโควตาจากเอกสารของเวอร์ชันที่ใช้)
- **Git/GitHub:** Git, GitHub (Issues, Projects, Actions, Releases, Secrets), pre-commit, gitleaks, Dependabot
- **โมเดลฐาน:** ตรวจรายชื่อโมเดลที่รองรับไทยล่าสุด ณ ต้นสัปดาห์ที่ 9 (ตระกูล Typhoon, Qwen, Gemma, SeaLLM เป็นจุดเริ่มค้นหา)

> หมายเหตุ: ระบบนี้เป็นโปรเจกต์เรียนรู้ ไม่ใช่คำปรึกษากฎหมายหรือภาษี ตัวเลขอัตราภาษีและเงื่อนไขทุกอย่างต้องตรวจจากแหล่งทางการเสมอ
