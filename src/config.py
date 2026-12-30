"""Central configuration for Campus Helpdesk AI."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "Student_Helpdesk_Tickets.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
DB_PATH = DATA_DIR / "campus_helpdesk.db"
EXPORTS_DIR = OUTPUTS_DIR / "exports"

# Model artifact paths
ML_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
DL_MODEL_PATH = MODELS_DIR / "lstm_model.keras"
VOCAB_PATH = MODELS_DIR / "vocabulary.json"
LABEL_MAPPING_PATH = MODELS_DIR / "label_mapping.json"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.json"

# Output artifact paths
EVALUATION_RESULTS_CSV = OUTPUTS_DIR / "evaluation_results.csv"
CLASSIFICATION_REPORT_TXT = OUTPUTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_PNG = OUTPUTS_DIR / "model_comparison.png"
TRAINING_CURVES_PNG = OUTPUTS_DIR / "training_curves.png"
EDA_CATEGORY_SPLIT_PNG = OUTPUTS_DIR / "eda_category_split.png"
EDA_MESSAGE_LENGTH_PNG = OUTPUTS_DIR / "eda_message_length.png"
TEST_RESULTS_CSV = OUTPUTS_DIR / "test_results.csv"

# Reproducibility
RANDOM_SEED = 42

# Domain definitions
CATEGORIES = ["Assessment", "Attendance", "Schedule", "Technical"]

CATEGORY_TO_DEPARTMENT = {
    "Technical": "IT Support",
    "Attendance": "Attendance Coordinator",
    "Assessment": "Assessment Team",
    "Schedule": "Academic Coordinator",
}

DEPARTMENTS = [
    "IT Support",
    "Attendance Coordinator",
    "Assessment Team",
    "Academic Coordinator",
]

# LSTM hyperparameters (per assessment specification)
LSTM_MAX_LEN = 40
LSTM_EMBEDDING_DIM = 32
LSTM_UNITS = 32
LSTM_BATCH_SIZE = 16
LSTM_EPOCHS = 10

# Inference and ticket workflow defaults
DEFAULT_MANUAL_REVIEW_THRESHOLD = 0.60
DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD = 0.55

VALID_STATUSES = [
    "Open",
    "Manual Review",
    "Assigned",
    "In Progress",
    "Resolved",
]

VALID_PRIORITIES = ["Low", "Medium", "High", "Urgent"]

# Category-based instant resolution suggestions (general guidance, not guaranteed resolutions)
RESOLUTION_SUGGESTIONS = {
    "Technical": [
        "Restart the notebook or application.",
        "Check internet connectivity.",
        "Verify login credentials without requesting or sharing passwords.",
        "Contact IT Support if the issue persists.",
    ],
    "Attendance": [
        "Verify the attendance record in the student portal.",
        "Collect relevant class details (date, session name, and instructor).",
        "Contact the Attendance Coordinator for record verification.",
    ],
    "Assessment": [
        "Check assignment instructions, rubric, and official deadlines.",
        "Contact the Assessment Team with your course and submission details.",
        "Request clarification or an extension through official channels.",
    ],
    "Schedule": [
        "Check the official timetable for recent announcements or updates.",
        "Confirm session timings, venue, or mode with the Academic Coordinator.",
    ],
}

RESOLUTION_DISCLAIMER = (
    "Note: These are general category-based suggestions, not guaranteed resolutions. "
    "Staff review and department confirmation remain authoritative."
)

PROBABILITY_DISCLAIMER = (
    "Model probabilities reflect relative class scores from a small educational dataset "
    "and are NOT calibrated measures of certainty. A high score does not guarantee a correct prediction."
)
