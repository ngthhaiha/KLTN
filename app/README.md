# README.md
# Human Anomaly Detection and Classification Web System

Web app demo cho đề tài nghiên cứu: phát hiện và phân loại hành vi bất thường trong video giám sát.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React + Vite + TypeScript + Tailwind + Recharts |
| Backend | FastAPI + Python |
| Database | SQLite (`backend/anomaly.db`) |
| Storage | `backend/uploads/` (local) |
| AI Worker | `backend/worker.py` (import PyTorch pipeline) |

---

## Yêu cầu môi trường

- Python 3.10+
- Node.js 18+
- pip
- npm hoặc yarn

---

## Setup

### 1. Clone và chuẩn bị

```bash
git clone <repo>
cd <project>
```

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tạo file `.env` từ mẫu:
```bash
cp ../.env.example .env
```

Khởi tạo database:
```bash
python -c "from database import Base, engine; Base.metadata.create_all(engine)"
```

(Optional) Load seed data:
```bash
python seed.py
```

Chạy backend:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
```

Tạo file `.env`:
```bash
echo "VITE_API_URL=http://localhost:8000" > .env
```

Chạy frontend (dev):
```bash
npm run dev
```

---

## Truy cập

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |

---

## Cấu trúc thư mục

```
project/
├── backend/
│   ├── main.py          # FastAPI app + routes
│   ├── database.py      # SQLAlchemy + SQLite
│   ├── models.py        # ORM models
│   ├── schemas.py       # Pydantic schemas
│   ├── worker.py        # AI pipeline runner
│   ├── utils.py         # Helpers (generate_video_id, ...)
│   ├── uploads/         # Video files (auto-created)
│   ├── anomaly.db       # SQLite database (auto-created)
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── pages/       # Upload, Queue, VideoDetail, Dashboard, Alerts, Profile
│       ├── components/  # StatusBadge, Toast, Timeline, ...
│       ├── api/         # api.ts — tất cả API calls
│       └── types/       # TypeScript interfaces
├── REQUIREMENTS.md      # FRD đầy đủ
├── DATABASE_SCHEMA.md   # Schema SQLite
├── UI_FLOW.md           # Màn hình và luồng UI
├── AGENTS.md            # Rules cho AI agent
├── PROGRESS.md          # Trạng thái build
└── .env.example
```

---

## Integrate AI Pipeline

Worker stub ở `backend/worker.py` — hai function cần thay:

```python
def run_phase1(video_path: str) -> list[dict]:
    # Thay bằng import và gọi Phase 1 model thật
    # Phải trả về: [{"start_time": float, "end_time": float, "anomaly_score": float}]
    ...

def run_phase2(video_path: str, segment: dict) -> dict:
    # Thay bằng import và gọi Phase 2 model thật
    # Phải trả về: {"predicted_class": str, "confidence_score": float}
    ...
```

---

## Video Processing Flow

```
User upload → FastAPI lưu file → tạo Video record (WAITING) + ProcessingJob (PENDING)
→ BackgroundTask → worker.py poll job FIFO (concurrency = 1)
→ Phase 1: Anomaly Detection  (progress_step: PHASE1_START → PHASE1_DONE)
→ Phase 2: Classification     (progress_step: PHASE2_DONE)
→ Lưu segments vào DB → video status: PENDING_CONFIRM
→ User review segments → Submit Feedback cho từng segment
→ Tất cả segments đã feedback → video status: COMPLETED
```

---

## Supported Video Formats

`.mp4` `.avi` `.mov`

---

## Anomaly Classes (15 labels)

`Abuse` `Arrest` `Arson` `Assault` `Burglary` `Explosion` `Fighting` `RoadAccidents` `Robbery` `Shooting` `Shoplifting` `Stealing` `Vandalism` `Normal` `Other`
