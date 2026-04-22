from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import re
import cv2
import numpy as np
import pytesseract
from PIL import Image
import io
from difflib import SequenceMatcher
# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Explainable AI - ILPD Liver Disease")

# -----------------------------
# Load model and create explainer
# -----------------------------
model = joblib.load("models/ilpd_model.pkl")
booster = model.named_steps["clf"]
explainer = shap.TreeExplainer(booster)

# -----------------------------
# Create directory for plots
# -----------------------------
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# -----------------------------
# Input schema — all fields optional, missing ones filled with dataset medians
# -----------------------------
from typing import Optional

class PatientData(BaseModel):
    Age: Optional[float] = None
    Gender: Optional[int] = None
    Total_Bilirubin: Optional[float] = None
    Direct_Bilirubin: Optional[float] = None
    Alkaline_Phosphotase: Optional[float] = None
    Alamine_Aminotransferase: Optional[float] = None
    Aspartate_Aminotransferase: Optional[float] = None
    Total_Proteins: Optional[float] = None
    Albumin: Optional[float] = None
    Albumin_and_Globulin_Ratio: Optional[float] = None

# -----------------------------
# Default (median) values for missing fields — based on ILPD dataset statistics
# -----------------------------
FIELD_DEFAULTS = {
    "Age": 45.0,
    "Gender": 1,                      # Male (majority class in dataset)
    "Total_Bilirubin": 1.0,
    "Direct_Bilirubin": 0.3,
    "Alkaline_Phosphotase": 208.0,
    "Alamine_Aminotransferase": 35.0,
    "Aspartate_Aminotransferase": 42.0,
    "Total_Proteins": 6.8,
    "Albumin": 3.1,
    "Albumin_and_Globulin_Ratio": 0.9,
}

# -----------------------------
# Gender value mapping — all textual representations → 0 or 1
# -----------------------------
GENDER_MAP = {
    # Male → 1
    "male": 1, "m": 1, "1": 1, "man": 1, "boy": 1,
    "ذكر": 1, "رجل": 1, "ولد": 1,
    # Female → 0
    "female": 0, "f": 0, "0": 0, "woman": 0, "girl": 0,
    "أنثى": 0, "انثى": 0, "امرأة": 0, "بنت": 0, "female": 0,
}

def parse_gender(raw_val: str) -> Optional[int]:
    """Convert any gender text representation to 0/1. Returns None if unrecognized."""
    cleaned = raw_val.strip().lower()
    # Direct lookup
    if cleaned in GENDER_MAP:
        return GENDER_MAP[cleaned]
    # Try numeric
    try:
        v = int(float(cleaned))
        if v in (0, 1):
            return v
    except ValueError:
        pass
    # Partial match — e.g. "male patient" → 1
    for key, val in GENDER_MAP.items():
        if key and key in cleaned:
            return val
    return None

# -----------------------------
# Field mapping — every known alias/abbreviation for each feature
# -----------------------------
FIELD_MAPPING = {
    # ── Age ──────────────────────────────────────────────────────────────────
    "Age": [
        "age", "age (years)", "age(years)", "age_years", "age years",
        "patient age", "pt age",
        "yrs", "years", "yr",
        "عمر", "سن", "العمر",
    ],

    # ── Gender ───────────────────────────────────────────────────────────────
    "Gender": [
        "gender", "sex", "gender (1=male,0=female)", "gender(1=male,0=female)",
        "m/f", "male/female", "male female",
        "جنس", "النوع", "نوع", "جنس المريض",
    ],

    # ── Total Bilirubin ──────────────────────────────────────────────────────
    "Total_Bilirubin": [
        # full names
        "total bilirubin", "total_bilirubin", "bilirubin total", "bilirubin,total",
        "bilirubin - total", "total bilirubin (mg/dl)",
        # common abbreviations
        "tb", "t.b", "t.b.", "t-b",
        "tbil", "tbili", "t.bil", "t bil", "t bilirubin",
        "tot bilirubin", "tot. bilirubin", "total bili",
        "serum bilirubin", "s.bilirubin", "s bilirubin", "s. bilirubin",
        # arabic
        "بيليروبين كلي", "البيليروبين الكلي", "بيليروبين",
    ],

    # ── Direct Bilirubin ─────────────────────────────────────────────────────
    "Direct_Bilirubin": [
        # full names
        "direct bilirubin", "direct_bilirubin", "bilirubin direct",
        "bilirubin,direct", "bilirubin - direct", "direct bilirubin (mg/dl)",
        # abbreviations
        "db", "d.b", "d.b.", "d-b",
        "dbil", "dbili", "d.bil", "d bil", "d bilirubin",
        "dir bilirubin", "dir. bilirubin", "direct bili",
        # alternative clinical names
        "conjugated bilirubin", "conj bilirubin", "conj. bilirubin",
        # arabic
        "بيليروبين مباشر", "البيليروبين المباشر",
    ],

    # ── Alkaline Phosphatase ─────────────────────────────────────────────────
    "Alkaline_Phosphotase": [
        # full names
        "alkaline phosphotase", "alkaline phosphatase",
        "alkaline_phosphotase", "alkaline_phosphatase",
        "phosphatase alkaline", "phosphatase,alkaline",
        "alkaline phosphatase (u/l)", "alkaline phosphotase (u/l)",
        # abbreviations — ALP is the universal standard
        "alp", "a.l.p", "a.l.p.",
        "alkp", "alk", "ap",
        "alk phos", "alk. phos", "alk.phos", "alkphos",
        "alk phosphatase", "alk. phosphatase",
        "alk phosph", "alk. phosph",
        "alkaline phos", "alkal phos", "alkal. phos.", "alkal phosphatase",
        "serum alp", "s.alp", "s alp", "s. alp",
        # arabic
        "فوسفاتاز قلوي", "الفوسفاتاز القلوي", "إنزيم الفوسفاتاز",
    ],

    # ── Alanine Aminotransferase (ALT / SGPT) ────────────────────────────────
    "Alamine_Aminotransferase": [
        # full names
        "alamine aminotransferase", "alanine aminotransferase",
        "alamine_aminotransferase", "alanine_aminotransferase",
        "alanine transaminase", "alamine transaminase",
        "ala aminotransferase", "alanine aminotransf",
        "alanine aminotransferase (u/l)", "alt (u/l)",
        # abbreviations — ALT is the universal standard
        "alt", "a.l.t", "a.l.t.",
        "alt (sgpt)", "sgpt (alt)", "alt/sgpt",
        "serum alt", "s.alt", "s alt", "s. alt",
        # old name SGPT
        "sgpt", "s.g.p.t", "s.g.p.t.", "serum sgpt",
        # GPT
        "gpt", "glutamic pyruvic transaminase",
        # arabic
        "ألانين أمينوترانسفيراز", "إنزيم alt", "إنزيم الكبد alt",
    ],

    # ── Aspartate Aminotransferase (AST / SGOT) ──────────────────────────────
    "Aspartate_Aminotransferase": [
        # full names
        "aspartate aminotransferase", "aspartate_aminotransferase",
        "aspartate transaminase", "aspartic aminotransferase",
        "asp aminotransferase", "aspartate aminotransf",
        "aspartate aminotransferase (u/l)", "ast (u/l)",
        # abbreviations — AST is the universal standard
        "ast", "a.s.t", "a.s.t.",
        "ast (sgot)", "sgot (ast)", "ast/sgot",
        "serum ast", "s.ast", "s ast", "s. ast",
        # old name SGOT
        "sgot", "s.g.o.t", "s.g.o.t.", "serum sgot",
        # GOT
        "got", "glutamic oxaloacetic transaminase", "oxaloacetic transaminase",
        # arabic
        "أسبارتات أمينوترانسفيراز", "إنزيم ast", "إنزيم الكبد ast",
    ],

    # ── Total Proteins ───────────────────────────────────────────────────────
    "Total_Proteins": [
        # full names
        "total proteins", "total_proteins", "total protein",
        "proteins total", "protein total",
        "total protein (g/dl)", "total proteins (g/dl)",
        # abbreviations — TP is the universal standard
        "tp", "t.p", "t.p.",
        "t protein", "t. protein", "t proteins", "t. proteins",
        "tot protein", "tot. protein", "tot proteins",
        "total prot", "tot prot", "prot total",
        "serum total protein", "s. total protein", "s.tp",
        # arabic
        "بروتين كلي", "البروتين الكلي", "بروتين",
    ],

    # ── Albumin ──────────────────────────────────────────────────────────────
    "Albumin": [
        # full names
        "albumin", "albumin (g/dl)",
        # abbreviations — ALB is the universal standard
        "alb", "a.l.b", "a.l.b.", "alb.",
        "album",
        "serum albumin", "s. albumin", "s albumin", "s.albumin",
        "serum alb", "s.alb", "s. alb",
        # arabic
        "ألبومين", "الألبومين",
    ],

    # ── Albumin/Globulin Ratio ───────────────────────────────────────────────
    "Albumin_and_Globulin_Ratio": [
        # full names
        "albumin and globulin ratio", "albumin_and_globulin_ratio",
        "albumin globulin ratio", "albumin/globulin ratio",
        "albumin/globulin", "albumin to globulin ratio",
        "alb/glob ratio", "alb/glob", "alb/globulin",
        # abbreviations — A/G is the universal standard
        "a/g ratio", "a/g", "ag ratio", "ag_ratio",
        "a:g ratio", "a:g",
        "a-g ratio", "a-g",
        "agr",
        # arabic
        "نسبة الألبومين للجلوبيولين", "نسبة أ/ج", "نسبة ألبومين جلوبيولين",
    ],
}

# Pre-build a fast lookup: normalized_alias → canonical_name
_ALIAS_LOOKUP: dict[str, str] = {}
for _canonical, _aliases in FIELD_MAPPING.items():
    for _alias in _aliases:
        _ALIAS_LOOKUP[_alias.lower().strip()] = _canonical
    _ALIAS_LOOKUP[_canonical.lower().strip()] = _canonical  # canonical maps to itself

def normalize_key(text: str) -> str:
    """
    Normalize OCR text for matching:
    - lowercase
    - collapse dots/dashes/underscores/slashes to space
    - collapse multiple spaces
    """
    text = text.lower().strip()
    # Remove units in parentheses: "(mg/dl)", "(u/l)", "(g/dl)" etc.
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'[:\-_/\\]+', ' ', text)
    text = re.sub(r'\.+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def map_field(raw_key: str) -> Optional[str]:
    """
    Map a raw OCR field name to a canonical feature name.
    Strategy (in order of priority):
    1. Exact match after normalization
    2. Exact match on abbreviated key (e.g. "tb" → Total_Bilirubin)
    3. Substring containment
    """
    raw_norm = normalize_key(raw_key)

    # 1. Exact match in pre-built lookup
    if raw_norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[raw_norm]

    # 2. Exact match on each alias after normalizing
    for alias, canonical in _ALIAS_LOOKUP.items():
        if normalize_key(alias) == raw_norm:
            return canonical

    # 3. Substring match — alias fully contained in raw, or raw fully contained in alias
    #    Only allow if alias length >= 2 to avoid single-letter false positives
    for alias, canonical in _ALIAS_LOOKUP.items():
        norm_alias = normalize_key(alias)
        if len(norm_alias) >= 2 and (norm_alias == raw_norm
                                      or (len(raw_norm) >= 3 and norm_alias in raw_norm)
                                      or (len(norm_alias) >= 4 and raw_norm in norm_alias)):
            return canonical

    return None

def fill_missing_with_defaults(extracted: dict) -> tuple[dict, list[str], list[str]]:
    """
    Fill any missing features with their dataset median (default) values.
    Returns (complete_dict, found_fields, defaulted_fields).
    """
    complete = {}
    found = []
    defaulted = []
    for field in FIELD_DEFAULTS:
        if field in extracted and extracted[field] is not None:
            complete[field] = extracted[field]
            found.append(field)
        else:
            complete[field] = FIELD_DEFAULTS[field]
            defaulted.append(field)
    return complete, found, defaulted
import cv2



def smart_crop_fields(image: np.ndarray) -> np.ndarray:
    """
    Professional cropping using:
    - Line grouping
    - Fuzzy matching
    - Bounding box merging
    """
    h, w = image.shape[:2]

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    n = len(data['text'])

    # -----------------------------
    # 1. Group words into lines
    # -----------------------------
    lines = {}

    for i in range(n):
        text = data['text'][i].strip()
        if not text:
            continue

        line_num = data['line_num'][i]

        if line_num not in lines:
            lines[line_num] = {
                "text": [],
                "coords": []
            }

        lines[line_num]["text"].append(text)
        lines[line_num]["coords"].append((
            data['left'][i],
            data['top'][i],
            data['width'][i],
            data['height'][i]
        ))

    # -----------------------------
    # 2. Detect lines containing fields
    # -----------------------------
    matched_boxes = []

    for line in lines.values():
        line_text = " ".join(line["text"]).lower()
        norm_line = normalize_key(line_text)

        # compare with all aliases
        for alias in _ALIAS_LOOKUP.keys():
            norm_alias = normalize_key(alias)

            if len(norm_alias) < 3:
                continue

            # fuzzy match
            if similar(norm_line, norm_alias) > 0.75 or norm_alias in norm_line:
                # get bounding box of the whole line
                xs = [c[0] for c in line["coords"]]
                ys = [c[1] for c in line["coords"]]
                ws = [c[2] for c in line["coords"]]
                hs = [c[3] for c in line["coords"]]

                x_min = min(xs)
                y_min = min(ys)
                x_max = max([x + w for x, w in zip(xs, ws)])
                y_max = max([y + h for y, h in zip(ys, hs)])

                matched_boxes.append((x_min, y_min, x_max, y_max))
                break

    # -----------------------------
    # 3. Merge all boxes
    # -----------------------------
    if not matched_boxes:
        return image

    x_min = min([b[0] for b in matched_boxes])
    y_min = min([b[1] for b in matched_boxes])
    x_max = max([b[2] for b in matched_boxes])
    y_max = max([b[3] for b in matched_boxes])

    # padding
    pad = 40
    x_min = max(x_min - pad, 0)
    y_min = max(y_min - pad, 0)
    x_max = min(x_max + pad, w)
    y_max = min(y_max + pad, h)

    return image[y_min:y_max, x_min:x_max]

def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()


def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
    """Preprocess image to improve OCR accuracy."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 🔥 PROFESSIONAL CROP
    gray = smart_crop_fields(gray)

    # Resize if too small
    h, w = gray.shape
    if w < 1000:
        scale = 1000 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive thresholding for better text extraction
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )

    return thresh

def parse_value(canonical: str, raw_val: str) -> Optional[float]:
    """
    Convert a raw OCR value string to a float for the given canonical field.
    Handles:
    - Gender: text like male/female/M/F/ذكر/أنثى → 0 or 1
    - Numeric strings with commas, spaces, or leading/trailing noise
    """
    raw_val = raw_val.strip()

    if canonical == "Gender":
        # Try text mapping first
        gender_int = parse_gender(raw_val)
        if gender_int is not None:
            return float(gender_int)
        # Try numeric
        try:
            v = int(float(raw_val))
            if v in (0, 1):
                return float(v)
        except ValueError:
            pass
        return None

    # General numeric: remove commas (e.g. "1,200" → "1200") and strip noise
    clean = re.sub(r'[,\s]', '', raw_val)
    # Allow only digits, dot, and leading minus
    clean = re.sub(r'[^\d.\-]', '', clean)
    try:
        return float(clean)
    except ValueError:
        return None



def extract_values_from_ocr(text: str) -> dict:
    """
    Professional OCR parsing:
    - Strict line-based extraction
    - No cross-line value grabbing
    - Handles OCR noise safely
    """
    extracted = {}
    lines = text.split('\n')

    pat_colon = re.compile(r'^(.+?)\s*[:=]\s*(.+?)\s*$', re.IGNORECASE)
    pat_space = re.compile(r'^(.+?)\s+([\d,]+\.?\d*)\s*\S*\s*$', re.IGNORECASE)
    pat_gender = re.compile(r'^(.+?)\s+(male|female|m|f|ذكر|أنثى|انثى)\s*$', re.IGNORECASE)

    for line in lines:
        line = line.strip()
        if not line:
            continue

        line_lower = line.lower()

        # -----------------------------
        # 🚫 تجاهل سطور التاريخ بالكامل
        # -----------------------------
        if "date" in line_lower or "تاريخ" in line_lower:
            continue

        if re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', line):
            continue

        matched = False

        # -----------------------------
        # 🔥 Pattern matching (same line only)
        # -----------------------------
        for pat in (pat_colon, pat_gender, pat_space):
            m = pat.match(line)
            if not m:
                continue

            raw_key = m.group(1).strip()
            raw_val = m.group(2).strip()

            canonical = map_field(raw_key)
            if not canonical:
                continue

            val = parse_value(canonical, raw_val)

            # -----------------------------
            # 🔥 Age validation (VERY IMPORTANT)
            # -----------------------------
            if canonical == "Age":
                if val is None or not (0 < val < 120):
                    continue

            if val is not None and canonical not in extracted:
                extracted[canonical] = val
                matched = True
                break

        # -----------------------------
        # 🔥 SAFE fallback (same line only)
        # -----------------------------
        if not matched:
            tokens = line.split()

            for i in range(len(tokens)):
                for length in range(min(6, len(tokens) - i), 0, -1):

                    candidate_key = ' '.join(tokens[i:i + length])
                    canonical = map_field(candidate_key)

                    if not canonical or canonical in extracted:
                        continue

                    # ❌ مهم جدًا: امنع Age من fallback
                    if canonical == "Age":
                        continue

                    # اقرأ القيمة من نفس السطر فقط
                    remaining_tokens = tokens[i + length:]

                    for token in remaining_tokens:
                        val = parse_value(canonical, token)
                        if val is not None:
                            extracted[canonical] = val
                            matched = True
                            break

                    if matched:
                        break
                if matched:
                    break

    return extracted
# -----------------------------
# Root endpoint
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def root():
    return "<h2>ILPD Explainable AI API running. Go to <a href='/ui'>/ui</a></h2>"

# -----------------------------
# Web UI
# -----------------------------
@app.get("/ui", response_class=HTMLResponse)
def ui():
    return """
<!DOCTYPE html>
<html>
<head>
    <title>ILPD Liver Disease Predictor</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f4f6f8;
        }
        h2 {
            color: #2c3e50;
            text-align: center;
        }
        form {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px 20px;
            background-color: #fff;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            max-width: 600px;
            margin: 0 auto;
        }
        form label {
            font-weight: bold;
        }
        form input {
            padding: 5px;
            border-radius: 5px;
            border: 1px solid #ccc;
        }
        form button {
            grid-column: 1 / -1;
            padding: 10px;
            background-color: #3498db;
            color: #fff;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
        }
        form button:hover {
            background-color: #2980b9;
        }
        .result-card {
            background-color: #fff;
            padding: 15px;
            margin-top: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            max-width: 800px;
            margin-left: auto;
            margin-right: auto;
        }
        .plot-container {
            margin-top: 20px;
            background-color: #fff;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            margin-left: auto;
            margin-right: auto;
            text-align: center;
        }
        .plot-container h3 {
            margin-top: 0;
        }
        .plot-container iframe, .plot-container img {
            border-radius: 10px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.1);
            max-width: 100%;
            height: auto;
            display: block;
            margin-left: auto;
            margin-right: auto;
        }
        .plot-container iframe {
            border-radius: 10px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.1);
            width: 100%;
            height: 200px;
            margin-left: auto;
            margin-right: auto;
        }
        .plot-container img {
            margin-top: 20px;
            height: auto;
        }

        /* ---- OCR Upload Section ---- */
        .ocr-section {
            background-color: #fff;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            max-width: 600px;
            margin: 20px auto;
        }
        .ocr-section h3 {
            color: #2c3e50;
            margin-top: 0;
        }
        .ocr-section p {
            color: #555;
            font-size: 14px;
        }
        .upload-area {
            border: 2px dashed #3498db;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
            cursor: pointer;
            background-color: #f0f7ff;
            transition: background 0.2s;
        }
        .upload-area:hover {
            background-color: #dceefb;
        }
        .upload-area input[type=file] {
            display: none;
        }
        .upload-area label {
            cursor: pointer;
            font-size: 15px;
            color: #3498db;
            font-weight: bold;
        }
        #ocr-preview {
            margin-top: 10px;
            max-width: 100%;
            border-radius: 8px;
            display: none;
        }
        #ocr-btn {
            margin-top: 12px;
            width: 100%;
            padding: 10px;
            background-color: #27ae60;
            color: #fff;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 15px;
        }
        #ocr-btn:hover { background-color: #219a52; }
        #ocr-btn:disabled { background-color: #aaa; cursor: not-allowed; }

        .ocr-result {
            margin-top: 15px;
            padding: 12px;
            background-color: #f9f9f9;
            border-radius: 8px;
            border: 1px solid #ddd;
            font-size: 13px;
        }
        .ocr-result h4 { margin: 0 0 8px 0; color: #2c3e50; }
        .ocr-result table { width: 100%; border-collapse: collapse; }
        .ocr-result td, .ocr-result th {
            padding: 5px 10px;
            border: 1px solid #ddd;
            text-align: left;
        }
        .ocr-result th { background: #eaf2fb; }
        .missing-field { color: #e74c3c; font-style: italic; }
        .found-field { color: #27ae60; }
        .fill-btn {
            margin-top: 10px;
            width: 100%;
            padding: 9px;
            background-color: #8e44ad;
            color: #fff;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
        }
        .fill-btn:hover { background-color: #7d3c98; }
        .spinner {
            display: none;
            text-align: center;
            margin-top: 10px;
            color: #555;
        }
    </style>
</head>
<body>
    <h2>ILPD Liver Disease Predictor</h2>

    <!-- ===== OCR Upload Section ===== -->
    <div class="ocr-section">
        <h3>📷 رفع صورة التحليل (OCR)</h3>
        <p>ارفع صورة نتيجة التحليل وسيتم استخراج القيم تلقائياً وتعبئة النموذج.</p>

        <div class="upload-area" onclick="document.getElementById('ocr-file-input').click()">
            <label>اضغط هنا لاختيار صورة التحليل</label>
            <input type="file" id="ocr-file-input" accept="image/*">
        </div>
        <img id="ocr-preview" src="" alt="معاينة الصورة">

        <button id="ocr-btn" disabled>استخراج القيم من الصورة</button>
        <div class="spinner" id="ocr-spinner">⏳ جارٍ معالجة الصورة...</div>

        <div class="ocr-result" id="ocr-result" style="display:none;">
            <h4>نتائج الاستخراج:</h4>
            <table id="ocr-table">
                <thead><tr><th>الحقل</th><th>القيمة المستخرجة</th><th>الحالة</th></tr></thead>
                <tbody id="ocr-table-body"></tbody>
            </table>
            <button class="fill-btn" id="fill-form-btn">تعبئة النموذج بالقيم المستخرجة</button>
        </div>
    </div>

    <!-- ===== Manual Form ===== -->
    <form id="patient-form">
        <label>Age:</label><input type="number" step="0.1" name="Age" value="45">
        <label>Gender (1=Male,0=Female):</label><input type="number" name="Gender" value="1">
        <label>Total Bilirubin:</label><input type="number" step="0.01" name="Total_Bilirubin" value="1.3">
        <label>Direct Bilirubin:</label><input type="number" step="0.01" name="Direct_Bilirubin" value="0.4">
        <label>Alkaline Phosphotase:</label><input type="number" name="Alkaline_Phosphotase" value="200">
        <label>Alamine Aminotransferase:</label><input type="number" name="Alamine_Aminotransferase" value="30">
        <label>Aspartate Aminotransferase:</label><input type="number" name="Aspartate_Aminotransferase" value="40">
        <label>Total Proteins:</label><input type="number" step="0.01" name="Total_Proteins" value="6.8">
        <label>Albumin:</label><input type="number" step="0.01" name="Albumin" value="3.0">
        <label>Albumin/Globulin Ratio:</label><input type="number" step="0.01" name="Albumin_and_Globulin_Ratio" value="0.9">
        <button type="submit">Predict</button>
    </form>

    <div class="result-card" id="result-card" style="display:none;">
        <h3>Prediction Result</h3>
        <pre id="result"></pre>
    </div>

    <div class="plot-container" id="plots" style="display:none;">
        <h3>SHAP Force Plot</h3>
        <iframe id="shap-force" src=""></iframe>

        <h3>SHAP Bar Plot</h3>
        <img id="shap-bar" src="" alt="SHAP bar plot">
    </div>

    <script>
        // ===== OCR Logic =====
        let ocrExtracted = {};

        const fileInput = document.getElementById('ocr-file-input');
        const ocrPreview = document.getElementById('ocr-preview');
        const ocrBtn = document.getElementById('ocr-btn');
        const ocrResultDiv = document.getElementById('ocr-result');
        const ocrTableBody = document.getElementById('ocr-table-body');
        const fillFormBtn = document.getElementById('fill-form-btn');
        const ocrSpinner = document.getElementById('ocr-spinner');

        const ALL_FIELDS = [
            "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
            "Alkaline_Phosphotase", "Alamine_Aminotransferase",
            "Aspartate_Aminotransferase", "Total_Proteins",
            "Albumin", "Albumin_and_Globulin_Ratio"
        ];

        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (!file) return;
            const reader = new FileReader();
            reader.onload = (ev) => {
                ocrPreview.src = ev.target.result;
                ocrPreview.style.display = 'block';
                ocrBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        });

        ocrBtn.addEventListener('click', async () => {
            const file = fileInput.files[0];
            if (!file) return;

            ocrBtn.disabled = true;
            ocrSpinner.style.display = 'block';
            ocrResultDiv.style.display = 'none';

            const formData = new FormData();
            formData.append('file', file);

            try {
                const response = await fetch('/ocr-extract', {
                    method: 'POST',
                    body: formData
                });
                const json = await response.json();
                ocrExtracted = json.complete_values || {};
                const foundFields = json.fields_found || [];
                const defaultedFields = json.fields_defaulted || [];
                const defaultValues = json.default_values_used || {};

                // Render table
                ocrTableBody.innerHTML = '';
                ALL_FIELDS.forEach(field => {
                    const tr = document.createElement('tr');
                    const isFound = foundFields.includes(field);
                    const isDefaulted = defaultedFields.includes(field);
                    const val = isFound
                        ? json.extracted_values[field]
                        : (isDefaulted ? defaultValues[field] : '-');
                    const statusClass = isFound ? 'found-field' : 'missing-field';
                    const statusText = isFound
                        ? '✅ تم الاستخراج'
                        : `⚠️ قيمة افتراضية (${defaultValues[field]})`;
                    tr.innerHTML = `
                        <td>${field}</td>
                        <td>${val}</td>
                        <td class="${statusClass}">${statusText}</td>
                    `;
                    ocrTableBody.appendChild(tr);
                });

                ocrResultDiv.style.display = 'block';
            } catch (err) {
                alert('حدث خطأ أثناء معالجة الصورة: ' + err.message);
            } finally {
                ocrBtn.disabled = false;
                ocrSpinner.style.display = 'none';
            }
        });

        fillFormBtn.addEventListener('click', () => {
            const form = document.getElementById('patient-form');
            ALL_FIELDS.forEach(field => {
                if (ocrExtracted[field] !== undefined) {
                    const input = form.querySelector(`[name="${field}"]`);
                    if (input) input.value = ocrExtracted[field];
                }
            });
            // Scroll to form
            form.scrollIntoView({ behavior: 'smooth' });
        });

        // ===== Prediction Logic (unchanged) =====
        const form = document.getElementById("patient-form");
        const resultEl = document.getElementById("result");
        const resultCard = document.getElementById("result-card");
        const shapBar = document.getElementById("shap-bar");
        const shapForce = document.getElementById("shap-force");
        const plotsDiv = document.getElementById("plots");

        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            const formData = new FormData(form);
            const data = {};
            formData.forEach((value, key) => { data[key] = parseFloat(value); });

            const response = await fetch("/predict", {
                method: "POST",
                headers: {"Content-Type":"application/json"},
                body: JSON.stringify(data)
            });

            const json = await response.json();

            // Show prediction
            resultEl.textContent = JSON.stringify(json, null, 2);
            resultCard.style.display = "block";

            // Show plots
            shapForce.src = json.shap_force_html_path;
            shapBar.src = json.shap_bar_plot;
            plotsDiv.style.display = "block";
        });
    </script>
</body>
</html>
    """

# -----------------------------
# OCR Extract endpoint
# -----------------------------
@app.post("/ocr-extract")
async def ocr_extract(file: UploadFile = File(...)):
    """
    Receive an image of a lab report, run Tesseract OCR,
    extract field values using the FIELD_MAPPING, fill missing fields with
    dataset medians, and return everything the UI needs.
    """
    image_bytes = await file.read()

    # Preprocess image for better OCR
    processed_img = preprocess_image_for_ocr(image_bytes)

    # Run Tesseract OCR — try multiple PSM modes and pick the one that extracts most fields
    configs = [
        "--psm 6",   # Assume uniform block of text
        "--psm 4",   # Assume single column of text
        "--psm 11",  # Sparse text
    ]

    best_extracted = {}
    best_raw_text = ""
    best_count = 0

    for cfg in configs:
        try:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg, lang="eng+ara")
        except Exception:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg)

        extracted = extract_values_from_ocr(raw_text)

        if len(extracted) > best_count:
            best_count = len(extracted)
            best_extracted = extracted
            best_raw_text = raw_text

    # Fill missing features with dataset median defaults
    complete_values, found_fields, defaulted_fields = fill_missing_with_defaults(best_extracted)

    return {
        # Values ready to send straight to /predict (all 10 fields present)
        "complete_values": complete_values,
        # Only what OCR actually found
        "extracted_values": best_extracted,
        "fields_found": found_fields,
        # Fields that were absent in the image — filled with defaults
        "fields_defaulted": defaulted_fields,
        "default_values_used": {f: FIELD_DEFAULTS[f] for f in defaulted_fields},
        "raw_ocr_text": best_raw_text,
    }

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: PatientData):
    df_raw = pd.DataFrame([data.dict()])

    # Preprocess input
    X_processed = model.named_steps["preprocessor"].transform(df_raw)

    # Prediction
    pred = booster.predict(X_processed)[0]
    proba = booster.predict_proba(X_processed)[0,1]

    # SHAP values
    shap_values = explainer.shap_values(X_processed)
    shap_vec = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
    shap_dict = dict(zip(df_raw.columns, shap_vec))

    # -----------------------------
    # Bar plot
    # -----------------------------
    bar_path = os.path.join(PLOT_DIR, "shap_bar_plot.png")
    plt.figure(figsize=(8,5))
    plt.barh(df_raw.columns, shap_vec)
    plt.xlabel("SHAP value")
    plt.title("Feature importance (SHAP)")
    plt.tight_layout()
    plt.savefig(bar_path)
    plt.close()

    # -----------------------------
    # Force plot (interactive HTML)
    # -----------------------------
    force_html_path = os.path.join(PLOT_DIR, "shap_force_plot.html")
    force_plot = shap.force_plot(
        explainer.expected_value, shap_vec, df_raw, matplotlib=False
    )
    shap.save_html(force_html_path, force_plot)

    return {
        "prediction": int(pred),
        "probability_liver_disease": float(proba),
        "meaning": "1 = Liver disease, 0 = No disease",
        "explanation": shap_dict,
        "shap_bar_plot": "/" + bar_path,
        "shap_force_html_path": "/plots/shap_force_plot.html"
    }

# -----------------------------
# Serve plots folder
# -----------------------------
from fastapi.staticfiles import StaticFiles
app.mount("/plots", StaticFiles(directory=PLOT_DIR), name="plots")