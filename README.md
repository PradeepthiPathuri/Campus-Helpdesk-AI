# Campus Helpdesk AI

**Intelligent Student Support and Ticket Management System**  
*Understand. Classify. Route. Resolve.*

> **Educational Prototype Notice:** Campus Helpdesk AI is an academic practical prototype trained on 240 fictional student queries. It is designed to assist staff triage and routing—not replace human judgement, guarantee accuracy, or act as a production helpdesk. No real student data is stored or transmitted externally.

---

## 1. Project Overview & Business Problem

Colleges receive large volumes of student support queries covering **Technical** problems, **Attendance** discrepancies, **Assessment** questions, and **Class Schedules**. Manually reading and forwarding every message slows response times and adds administrative overhead.

**Campus Helpdesk AI** automates first-pass triage using NLP classification while preserving human-in-the-loop oversight:
- Classifies incoming natural-language queries across four categories and recommends the responsible support department.
- Flags low-score (`< 0.60`) or mixed-category queries for **Manual Review**.
- Provides transparent rule-based priority assignment, TF-IDF duplicate ticket warnings, model-faithful explainability, immediate resolution suggestions, and persistent SQLite ticket management.

### Category-to-Department Mapping

| Category | Support Team |
|---|---|
| `Technical` | IT Support |
| `Attendance` | Attendance Coordinator |
| `Assessment` | Assessment Team |
| `Schedule` | Academic Coordinator |

---

## 2. Key Features

- **Leakage-Free ML & DL Training Pipeline (`train.py`):** Preserves the predefined `160 / 32 / 48` splits; fits TF-IDF and LSTM vocabularies strictly on training data.
- **Model Selection on Validation Macro F1:** Compares TF-IDF + Logistic Regression vs. Embedding + LSTM (32 units) on validation data before evaluating both once on the held-out test split.
- **Smart Prediction Engine (`src/prediction.py`):**
  - Input validation rejecting blank and whitespace-only queries.
  - Configurable manual-review threshold (default `0.60`) with explicit uncalibrated-probability disclaimer.
  - Transparent rule-based priority detection (`Low`, `Medium`, `High`, `Urgent`) with matched trigger reasons.
  - Heuristic multi-issue / mixed-category detection (top-two probabilities + margin + category keyword evidence).
  - TF-IDF cosine-similarity duplicate ticket detection against local ticket history.
  - Explainable AI (TF-IDF × Logistic Regression feature contributions when LR is selected; input-token masking sensitivity when LSTM is selected).
  - Category-based immediate resolution suggestions.
- **SQLite Ticket Management System (`src/database.py`, `src/ticket_service.py`):**
  - Full lifecycle: `Open → Assigned → In Progress → Resolved` plus `Manual Review`.
  - Parameterized SQL queries, accidental rapid duplicate submission protection, stale-analysis protection, search & multi-facet filtering, staff remarks, resolution notes, audit-preserved staff corrections (stored separately without auto-retraining), and CSV export.
- **6-Tab Professional Gradio Interface (`app.py`):** Preserved local & academic assessment UI (Home, Raise Ticket, Ticket History, Manual Review, Analytics Dashboard, Model Insights).
- **Production-Style 6-Page Streamlit App (`streamlit_app.py`):** Cloud-ready SaaS interface with sidebar navigation, `st.cache_resource` model caching, `st.session_state` workflow persistence, interactive Plotly charts, CSV downloads, and `.streamlit/config.toml` navy-and-white theming.
- **Standalone Colab Notebook (`notebooks/Campus_Helpdesk_AI.ipynb`):** Independently executable top-to-bottom without requiring `src/`.

---

## 3. Technology Stack

- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Deep Learning:** TensorFlow / Keras (CPU-compatible Embedding + LSTM)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Interfaces:** Streamlit (Cloud deployment) & Gradio Blocks (preserved academic UI)
- **Storage & Testing:** SQLite3, Pytest

---

## 4. System Architecture

```mermaid
flowchart TD
    A["Student_Helpdesk_Tickets.csv<br/>(240 records: 160 train / 32 val / 48 test)"] --> B["src/data_preparation.py<br/>EDA, Quality Checks, Predefined Split"]
    B --> C["src/train_ml.py<br/>TF-IDF + Logistic Regression"]
    B --> D["src/train_dl.py<br/>Train-Only Vocab + Embedding(32) + LSTM(32)"]
    C --> E["src/evaluation.py<br/>Validation Selection & Held-Out Test Eval"]
    D --> E
    E --> F["Saved Artifacts (models/ & outputs/)"]
    F --> G["src/prediction.py<br/>Smart Prediction Engine + XAI + Heuristics"]
    G --> H["src/ticket_service.py<br/>Analysis vs Submission Orchestration"]
    H --> I["src/database.py<br/>SQLite (tickets + staff_corrections)"]
    I --> J["src/analytics.py<br/>Real-Time KPIs & Plotly Charts"]
    H --> K["app.py (Gradio) & streamlit_app.py (Streamlit)"]
    J --> K
```

---

## 5. Application Workflow

```mermaid
flowchart LR
    U["Student Enters Query"] --> V["Input Validation<br/>(Reject Blank/Whitespace)"]
    V --> P["Fitted NLP Preprocessing<br/>& Selected Classifier"]
    P --> S["4-Class Probabilities<br/>+ Department Suggestion"]
    S --> H["Priority Rules + Multi-Issue<br/>Check + Duplicate Search + XAI"]
    H --> Sub["Student Clicks Submit Ticket"]
    Sub --> DB["SQLite Storage<br/>(Unique Ticket ID CH-XXXX)"]
    DB -->|Score < 0.60 or Ambiguous| MR["Manual Review Queue<br/>(Staff Verification/Override)"]
    DB -->|Meets Threshold| AS["Assigned to Department"]
    MR --> AS
    AS --> IP["In Progress"]
    IP --> RS["Resolved + Notes"]
    RS --> AN["Analytics Dashboard Updated"]
```

---

## 6. Dataset Details

Source file: `data/Student_Helpdesk_Tickets.csv`

- **Total records:** 240 fictional student queries (4 columns: `ticket_id`, `message`, `category`, `split`)
- **Missing / blank values:** 0 across all columns
- **Duplicate rows / ticket IDs / exact messages / normalized messages:** 0
- **Cross-split exact or normalized message overlaps:** 0 (`train vs validation = 0`, `train vs test = 0`, `validation vs test = 0`)
- **Message length:** 5 to 13 words (mean 8.57 words), fitting comfortably within the 40-token LSTM sequence length.

| Predefined Split | Assessment | Attendance | Schedule | Technical | Total |
|---|---:|---:|---:|---:|---:|
| **Train** | 40 | 40 | 40 | 40 | **160** |
| **Validation** | 8 | 8 | 8 | 8 | **32** |
| **Test** | 12 | 12 | 12 | 12 | **48** |
| **Total** | **60** | **60** | **60** | **60** | **240** |

---

## 7. Actual Model Comparison & Evaluation Results

All preprocessing and model parameters were fitted on the **160 training records only**. Model selection was performed strictly on **Validation Macro F1-score**, followed by a single evaluation on the **48-record held-out test split**.

| Model | Val Accuracy (n=32) | Val Macro F1 (Selection) | Test Accuracy (n=48) | Test Macro F1 | Test Precision | Test Recall | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| **TF-IDF + Logistic Regression** | **0.9375** | **0.9389** | **0.9583** | **0.9583** | **0.9599** | **0.9583** | **Yes** |
| **Embedding + LSTM (32 units)** | 0.7188 | 0.6869 | 0.7500 | 0.7426 | 0.8049 | 0.7500 | No |

### Model Selection Justification

**Selected Model:** `TF-IDF + Logistic Regression`  
On the 32-record validation split, TF-IDF + Logistic Regression achieved a substantially higher macro F1-score (`0.9389` vs `0.6869`). On a small 160-message dataset, sparse n-gram TF-IDF features generalize well, whereas the 32-unit LSTM reached `1.0000` training accuracy by epoch 10 while plateauing at `0.7188` validation accuracy (clear small-data overfitting).

### Held-Out Test Confusion Analysis (Selected Model)

On the 48-record test split, **TF-IDF + Logistic Regression** correctly classified **46 / 48** messages (`95.83%`), with **2 misclassifications**:
1. **Actual: `Attendance` → Predicted: `Schedule`:** *"I could not reach training on time because of a college class"* (contains timing/schedule tokens such as `training`, `time`, and `class`).
2. **Actual: `Assessment` → Predicted: `Attendance`:** *"I need guidance on completing an unfinished test"* (uses wording with low overlap against training assessment tokens like `assignment` or `quiz`).

Generated visual artifacts in `outputs/`:
- `outputs/model_comparison.png`
- `outputs/confusion_matrix.png`
- `outputs/training_curves.png`
- `outputs/eda_category_split.png`
- `outputs/eda_message_length.png`
- `outputs/evaluation_results.csv`
- `outputs/classification_report.txt`
- `outputs/test_results.csv`

---

## 8. Application Screenshots

Captured directly from the live running Gradio application (`http://127.0.0.1:7860`):

### Normal Confident Prediction (Technical → IT Support)
![Normal Prediction](screenshots/normal_prediction.png)

### Uncertain / Mixed Query Flagged for Manual Review
![Manual Review Flagged](screenshots/manual_review.png)

---

## 9. Installation, Training & Execution (Windows)

```bash
cd Campus_Helpdesk_AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Train Models & Generate Evaluation Artifacts
```bash
python train.py
```

### Launch the Web Applications

Both interfaces load saved artifacts from `models/` without retraining on startup. If artifacts are missing, they display a clear error instructing you to run `python train.py`.

**Option A — Production-Style Streamlit App (Cloud-Ready):**
```bash
streamlit run streamlit_app.py
```
Open in your browser: `http://localhost:8501`

**Option B — Preserved Gradio Assessment App:**
```bash
python app.py
```
Open in your browser: `http://127.0.0.1:7860`

---

## 9.1 GitHub & Streamlit Community Cloud Deployment

Campus Helpdesk AI is ready to deploy on **Streamlit Community Cloud** with zero paid APIs, zero external secrets, relative `pathlib` paths, CPU-only Linux dependencies, and pre-trained artifacts committed in `models/`.

### 1. Push the Repository to GitHub

Ensure the following tracked files and folders are committed inside your GitHub repository root (i.e., the contents of `Campus_Helpdesk_AI/`):

- `streamlit_app.py` *(Main file path)*
- `app.py`, `train.py`, `src/`
- `.streamlit/config.toml`
- `requirements.txt` *(CPU-compatible; uses `tensorflow-cpu` on Linux)*
- `data/Student_Helpdesk_Tickets.csv`
- `models/` (`logistic_regression.joblib`, `lstm_model.keras`, `vocabulary.json`, `label_mapping.json`, `selected_model.json`)
- `outputs/` (evaluation charts, CSVs, and `classification_report.txt`)
- `notebooks/Campus_Helpdesk_AI.ipynb`

```bash
cd Campus_Helpdesk_AI
git init
git add .
git commit -m "Deploy Campus Helpdesk AI (Streamlit + Gradio)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

### 2. Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **Create app** → **Yup, I have an app**.
3. Configure deployment settings:
   - **Repository:** `<your-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py` *(or `Campus_Helpdesk_AI/streamlit_app.py` if pushing the parent folder)*
4. Open **Advanced settings** and choose **Python 3.12** (tested with `numpy>=1.26.4,<2.1.0`, `scikit-learn>=1.5.0`, and `tensorflow-cpu>=2.17.0`).
5. Click **Deploy!** — Streamlit Cloud will install `requirements.txt` and start `streamlit_app.py` using `.streamlit/config.toml`.

> **Important Cloud Storage Limitation:** On Streamlit Community Cloud, the local SQLite database (`data/campus_helpdesk.db`) resides on an ephemeral container filesystem. Ticket records persist while the container is active, but are **not guaranteed to persist** across app restarts, sleep cycles, or redeployments. For permanent multi-user cloud storage, connect an external managed database (e.g., PostgreSQL/Supabase) in a future version.

---

## 10. Automated Testing

Run the full Pytest suite (covers data integrity, blank-input rejection, all required fictional queries, edge cases, stale-submission blocking, SQLite persistence, manual-review overrides, audit logging, empty analytics handling, and CSV export):

```bash
pytest tests -v
```

### Sample Recorded Query Outputs (`outputs/test_results.csv`)

| Test Case | Query | Predicted Category | Max Score | Suggested Team | Secondary (Heuristic) | Manual Review | Priority (Rule) |
|---|---|---|---:|---|---|---|---|
| Technical | My Python notebook keeps crashing whenever I run my code. | Technical | 0.6354 | IT Support | — | No | High |
| Attendance | I attended yesterday's lecture but my attendance is showing absent. | Attendance | 0.6278 | Attendance Coordinator | — | No | High |
| Assessment | Can I get an extension for submitting my assignment? | Assessment | 0.5869 | Assessment Team | — | Yes (`< 0.60`) | High |
| Schedule | What time is our next machine learning session? | Schedule | 0.7000 | Academic Coordinator | — | No | Medium |
| Mixed | My notebook is not working and my assignment submission is tomorrow. | Technical | 0.4345 | IT Support | Assessment | Yes | Urgent |
| Unknown Vocab | xyzzyx quux blargle zorpflax | Technical | 0.2991 | IT Support | — | Yes | Low |
| Empty Input | `""` | REJECTED | — | N/A | — | — | Clean validation error |

---

## 11. Limitations & Responsible AI

- **Small Fictional Dataset:** 240 rows (160 training) cannot cover all real-world student phrasing, typos, or institutional terminology.
- **Uncalibrated Probabilities:** Model scores are relative class probabilities, not calibrated certainty guarantees; even a correct prediction (such as the Assessment sample at `0.5869`) can fall below `0.60`, and a high score never guarantees correctness.
- **Heuristic Extensions:** Priority classification and multi-issue detection are transparent rule-based heuristics rather than trained models (the CSV contains single category labels only).
- **Demonstration Staff Controls:** Ticket History and Manual Review management panels are open demonstration controls without user authentication or role-based access control.
- **Human Oversight:** Staff corrections are logged separately in SQLite (`staff_corrections`) for auditing and never automatically retrain the deployed model.

---

## 12. Future Enhancements

- Expand the labeled dataset with anonymized real historical tickets and multi-label annotations.
- Add probability calibration (e.g., Platt scaling / isotonic regression) once a larger validation set is available.
- Introduce role-based authentication separating student portal access from staff triage queues.
- Support optional fine-tuned compact transformer encoders (e.g., DistilBERT) as an additional benchmark model.
