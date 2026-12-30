# Academic Submission Guide — Campus Helpdesk AI

**Student Name:** Pathuri Lakshmi Pradeepthi  
**Student ID:** 2300031006  
**Project:** Campus Helpdesk AI — Intelligent Student Support and Ticket Management System  
**Tagline:** *Understand. Classify. Route. Resolve.*

---

## 1. Files to Upload for the Academic Assessment

According to the assessment submission checklist (`Campus_Helpdesk_AI_Mini_Project.docx`), upload the following verified artifacts:

| Assessment Requirement | File Path in Project | Notes |
|---|---|---|
| **1. Executable Jupyter Notebook (Primary Source)** | `notebooks/Campus_Helpdesk_AI.ipynb` | Standalone, independently runnable in Google Colab (zero dependency on `src/`), pre-executed with all 17 code cells and 4 embedded charts. |
| **2. Python Application Source (Full System)** | `app.py`, `train.py`, `src/` | Complete modular ML/DL training, prediction, SQLite ticket service, analytics, and 6-tab Gradio UI. |
| **3. Evaluation Results (Accuracy & Macro F1)** | `outputs/evaluation_results.csv` and `outputs/classification_report.txt` | Genuine validation (`n=32`) and held-out test (`n=48`) metrics for both TF-IDF + Logistic Regression and Embedding + LSTM. |
| **4. Confusion Matrix (Selected Model)** | `outputs/confusion_matrix.png` | Held-out test confusion matrix for TF-IDF + Logistic Regression (46/48 correct; 2 genuine errors analyzed). |
| **5. Supporting Charts** | `outputs/model_comparison.png`, `outputs/training_curves.png` | Validation vs. test comparison chart and 10-epoch LSTM accuracy/loss curves. |
| **6. Screenshot 1 — Normal Confident Prediction** | `screenshots/normal_prediction.png` | Captured from live Gradio app (`Technical` → `IT Support`, score `63.5%`, Ready to Route). |
| **7. Screenshot 2 — Manual Review Flagged** | `screenshots/manual_review.png` | Captured from live Gradio app (mixed query flagged for Manual Review, score `43.5%`, secondary `Assessment`). |
| **8. Complete Packaged Archive** | `Campus_Helpdesk_AI_Submission.zip` (in workspace root `d:\calibo\Helpdesk\`) | Clean ZIP containing source code, dataset, trained models, evaluation outputs, screenshots, notebook, tests, and docs (excludes `.venv/` and runtime caches). |

---

## 2. Assessment Rubric Mapping (20 Marks)

| Criterion | Marks | Where Demonstrated |
|---|---:|---|
| **Data Preparation** | 4 | `src/data_preparation.py` & Notebook Sections 3–6: 240 rows verified, 0 nulls/duplicates/overlaps, predefined `160 / 32 / 48` splits preserved without random resplitting. |
| **ML Baseline** | 4 | `src/train_ml.py` & Notebook Sections 7–8: TF-IDF + Logistic Regression pipeline fitted on train only; Val Acc `0.9375`, Val Macro F1 `0.9389`; saved with Joblib. |
| **LSTM Implementation** | 5 | `src/train_dl.py` & Notebook Sections 9–12: Integer labels, train-only vocab with `<PAD>`/`<OOV>`, pad/truncate to 40 tokens, `Embedding(32) → LSTM(32) → Dense(4, softmax)`, Adam, sparse categorical cross-entropy, batch size 16, 10 epochs; Val Acc `0.7188`, Val Macro F1 `0.6869`. |
| **Evaluation & Selection** | 3 | `src/evaluation.py` & Notebook Sections 13–15: Selected TF-IDF + Logistic Regression strictly on Validation Macro F1 (`0.9389 > 0.6869`); single held-out test run (`0.9583` Acc / `0.9583` Macro F1 vs LSTM `0.7500` / `0.7426`); confusion matrix and error explanation included. |
| **UI & Testing** | 4 | `app.py`, `tests/`, `outputs/test_results.csv`, `screenshots/`, & Notebook Sections 16–19: Gradio UI, blank-input rejection, `0.60` manual-review threshold, all required queries tested, 10/10 automated Pytest checks passing, SQLite ticket management. |

---

## 3. Quick Viva Talking Points

1. **Why did we not use `train_test_split`?**  
   The dataset already provides a `split` column (`160 train`, `32 validation`, `48 test`) where related paraphrases are grouped together to prevent data leakage.
2. **How did we prevent preprocessing leakage?**  
   Both the `TfidfVectorizer` vocabulary and the LSTM word vocabulary (`vocabulary.json`) were fitted strictly on `X_train` (`160` rows). Validation and test messages only used `.transform()` or OOV lookup.
3. **Why was Logistic Regression selected over LSTM?**  
   Selection was made strictly on validation macro F1-score (`0.9389` vs `0.6869`) before looking at the test set. With only 160 training messages, LSTM memorized training text (`1.0000` train accuracy by epoch 10) and overfit validation (`0.7188`), whereas regularized TF-IDF + Logistic Regression generalized much better and offers direct feature-weight explainability.
4. **Which categories were confused on the test set?**  
   Only 2 of 48 test messages were misclassified by the selected model: one `Attendance` message mentioning "training on time because of a college class" was predicted as `Schedule`, and one `Assessment` message asking about an "unfinished test" was predicted as `Attendance`.
5. **What is the role of the 0.60 manual-review threshold?**  
   If the highest predicted class score is below `0.60` (or if heuristic multi-issue checks detect mixed categories), the ticket is routed to the **Manual Review** queue for staff verification. Model scores are uncalibrated and never guarantee a correct route.

---

## 4. Running the Notebook in Google Colab

1. Open Google Colab and upload `notebooks/Campus_Helpdesk_AI.ipynb`.
2. Click **Runtime → Run all**.
3. When prompted in Section 3 (if `Student_Helpdesk_Tickets.csv` is not already in `/content`), upload `data/Student_Helpdesk_Tickets.csv`.
4. All 20 sections execute sequentially, ending with a live shareable Gradio interface.
