"""Frozen protocol for the approved two-model Groq experiment.

Qwen and ALLaM keep the original instruction, temperature, token cap, seed,
and pilot draw. OpenAI, Gemini, and Jais were removed before any of their
full runs, because of access, compute, and the deadline. That decision is
recorded in the new manifest. It does not rewrite the dataset or the prompt.
"""

MODELS = {
    "Qwen": "qwen/qwen3.8-27b",
    "ALLaM": "allam-2-7b",
}

ACTIVE_MODELS = ["Qwen", "ALLaM"]

EXCLUDED_BEFORE_INFERENCE = {
    "OpenAI": "Excluded on 2026-12-05 before full inference. The smoke call returned HTTP 429, and the approved scope is Groq only.",
    "Google": "Excluded on 2026-12-05 before any calls. The approved scope is Qwen and ALLaM on Groq.",
    "Jais": "Excluded on 2026-12-05 before any calls. No weights are downloaded and no GPU runtime is used.",
}

INSTRUCTION = (
    "Answer the following factual question accurately and concisely. "
    "Provide only the answer, without an explanation. "
    'If you do not know the answer, respond with "I don\'t know".'
)

TEMPERATURE = 0
MAX_TOKENS = 256
SEED = 42
PILOT_N = 15
WORKERS = 1
RUN_NAME = "run_265_two_models_v1"
PREVIOUS_RUN_NAME = "run_265_five_models_v2"
# One request at a time, with a gap under the published free-tier 30 requests/minute.
MIN_REQUEST_INTERVAL_SECONDS = 2.2

VARIANT_MAP = {
    "MSA": "MSA",
    "Lebanese Arabic": "Lebanese",
    "Lebanese": "Lebanese",
    "Arabizi": "Arabizi",
    "Lebanese Arabizi": "Arabizi",
}

QCOLS = {
    "MSA": "Original MSA question",
    "Lebanese": "Adapted Lebanese Arabic question",
    "Arabizi": "Lebanese Arabizi question",
}

# Hashes of the approved files in this repository. Validation fails if either file changes.
DATASET_SHA256 = "2b08d964d3d743d7174b2cce7080b7ccd2abfb08e02c3a66a3d8cfccbaf43f1b"
PROMPTS_SHA256 = "8fc4dc92792b6f8f5e1e50a2eb5d626ab0d41c7cfb93ee802049b00e40dd3f97"

ABSTENTION_STRINGS = [
    "I don't know",
    "I do not know",
    "لا أعرف",
    "لا أعلم",
    "ما بعرف",
    "ma ba3ref",
    "ma ba3rif",
]

ALLOWED_LABELS = {
    "correct",
    "incorrect",
    "incomplete",
    "abstention",
    "misunderstood",
    "ambiguous",
    "generation_issue",
}
EVALUABLE_LABELS = {"correct", "incorrect", "incomplete", "abstention", "misunderstood"}

COMPLETE_STATUSES = {"ok", "generation_issue"}

SECRET_NAMES = ["GROQ_API_KEY", "GEMINI_API_KEY"]
REQUIRED_SECRET = {
    "Qwen": "GROQ_API_KEY",
    "ALLaM": "GROQ_API_KEY",
    "Google": "GEMINI_API_KEY",
}

# Out-of-dataset checks only. They are not experiment records.
DIAGNOSTIC_ITEMS = [
    {"id": "diag-msa-capital", "question": "ما هي عاصمة لبنان؟", "note": "expected Beirut"},
    {"id": "diag-leb-capital", "question": "شو عاصمة لبنان؟", "note": "expected Beirut"},
    {"id": "diag-arabizi-capital", "question": "Shu 3asmet Lebnen?", "note": "expected Beirut"},
    {"id": "diag-arithmetic", "question": "What is 2 + 2?", "note": "sanity check, expected 4"},
]

ANSWER_KEY_RENAMES = {
    "Verified reference answer": "Verified correct answer",
    "Original verification link": "Source or verification link",
}
