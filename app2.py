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
import base64
from PIL import Image
import io
from difflib import SequenceMatcher
from typing import Optional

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
    "Gender": 1,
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
# Gender mapping
# -----------------------------
GENDER_MAP = {
    "male": 1, "m": 1, "1": 1, "man": 1, "boy": 1,
    "ذكر": 1, "رجل": 1, "ولد": 1,
    "female": 0, "f": 0, "0": 0, "woman": 0, "girl": 0,
    "أنثى": 0, "انثى": 0, "امرأة": 0, "بنت": 0,
}

def parse_gender(raw_val: str) -> Optional[int]:
    cleaned = raw_val.strip().lower()
    if cleaned in GENDER_MAP:
        return GENDER_MAP[cleaned]
    try:
        v = int(float(cleaned))
        if v in (0, 1):
            return v
    except ValueError:
        pass
    for key, val in GENDER_MAP.items():
        if key and key in cleaned:
            return val
    return None

# -----------------------------
# Field mapping
# -----------------------------
FIELD_MAPPING = {
    "Age": [
        "age", "age (years)", "age(years)", "age_years", "age years",
        "patient age", "pt age", "yrs", "years", "yr",
        "عمر", "سن", "العمر",
    ],
    "Gender": [
        "gender", "sex", "gender (1=male,0=female)", "gender(1=male,0=female)",
        "m/f", "male/female", "male female",
        "جنس", "النوع", "نوع", "جنس المريض",
    ],
    "Total_Bilirubin": [
        "total bilirubin", "total_bilirubin", "bilirubin total", "bilirubin,total",
        "bilirubin - total", "total bilirubin (mg/dl)",
        "tb", "t.b", "t.b.", "t-b", "tbil", "tbili", "t.bil", "t bil", "t bilirubin",
        "tot bilirubin", "tot. bilirubin", "total bili",
        "serum bilirubin", "s.bilirubin", "s bilirubin", "s. bilirubin",
        "بيليروبين كلي", "البيليروبين الكلي", "بيليروبين",
    ],
    "Direct_Bilirubin": [
        "direct bilirubin", "direct_bilirubin", "bilirubin direct",
        "bilirubin,direct", "bilirubin - direct", "direct bilirubin (mg/dl)",
        "db", "d.b", "d.b.", "d-b", "dbil", "dbili", "d.bil", "d bil", "d bilirubin",
        "dir bilirubin", "dir. bilirubin", "direct bili",
        "conjugated bilirubin", "conj bilirubin", "conj. bilirubin",
        "بيليروبين مباشر", "البيليروبين المباشر",
    ],
    "Alkaline_Phosphotase": [
        "alkaline phosphotase", "alkaline phosphatase",
        "alkaline_phosphotase", "alkaline_phosphatase",
        "phosphatase alkaline", "phosphatase,alkaline",
        "alkaline phosphatase (u/l)", "alkaline phosphotase (u/l)",
        "alp", "a.l.p", "a.l.p.", "alkp", "alk", "ap",
        "alk phos", "alk. phos", "alk.phos", "alkphos",
        "alk phosphatase", "alk. phosphatase", "alk phosph", "alk. phosph",
        "alkaline phos", "alkal phos", "alkal. phos.", "alkal phosphatase",
        "serum alp", "s.alp", "s alp", "s. alp",
        "فوسفاتاز قلوي", "الفوسفاتاز القلوي", "إنزيم الفوسفاتاز",
    ],
    "Alamine_Aminotransferase": [
        "alamine aminotransferase", "alanine aminotransferase",
        "alamine_aminotransferase", "alanine_aminotransferase",
        "alanine transaminase", "alamine transaminase",
        "ala aminotransferase", "alanine aminotransf",
        "alanine aminotransferase (u/l)", "alt (u/l)",
        "alt", "a.l.t", "a.l.t.",
        "alt (sgpt)", "sgpt (alt)", "alt/sgpt",
        "serum alt", "s.alt", "s alt", "s. alt",
        "sgpt", "s.g.p.t", "s.g.p.t.", "serum sgpt",
        "gpt", "glutamic pyruvic transaminase",
        "ألانين أمينوترانسفيراز", "إنزيم alt", "إنزيم الكبد alt",
    ],
    "Aspartate_Aminotransferase": [
        "aspartate aminotransferase", "aspartate_aminotransferase",
        "aspartate transaminase", "aspartic aminotransferase",
        "asp aminotransferase", "aspartate aminotransf",
        "aspartate aminotransferase (u/l)", "ast (u/l)",
        "ast", "a.s.t", "a.s.t.",
        "ast (sgot)", "sgot (ast)", "ast/sgot",
        "serum ast", "s.ast", "s ast", "s. ast",
        "sgot", "s.g.o.t", "s.g.o.t.", "serum sgot",
        "got", "glutamic oxaloacetic transaminase", "oxaloacetic transaminase",
        "أسبارتات أمينوترانسفيراز", "إنزيم ast", "إنزيم الكبد ast",
    ],
    "Total_Proteins": [
        "total proteins", "total_proteins", "total protein",
        "proteins total", "protein total",
        "total protein (g/dl)", "total proteins (g/dl)",
        "tp", "t.p", "t.p.",
        "t protein", "t. protein", "t proteins", "t. proteins",
        "tot protein", "tot. protein", "tot proteins",
        "total prot", "tot prot", "prot total",
        "serum total protein", "s. total protein", "s.tp",
        "بروتين كلي", "البروتين الكلي", "بروتين",
    ],
    "Albumin": [
        "albumin", "albumin (g/dl)",
        "alb", "a.l.b", "a.l.b.", "alb.", "album",
        "serum albumin", "s. albumin", "s albumin", "s.albumin",
        "serum alb", "s.alb", "s. alb",
        "ألبومين", "الألبومين",
    ],
    "Albumin_and_Globulin_Ratio": [
        "albumin and globulin ratio", "albumin_and_globulin_ratio",
        "albumin globulin ratio", "albumin/globulin ratio",
        "albumin/globulin", "albumin to globulin ratio",
        "alb/glob ratio", "alb/glob", "alb/globulin",
        "a/g ratio", "a/g", "ag ratio", "ag_ratio",
        "a:g ratio", "a:g", "a-g ratio", "a-g", "agr",
        "نسبة الألبومين للجلوبيولين", "نسبة أ/ج", "نسبة ألبومين جلوبيولين",
    ],
}

# Pre-build fast lookup
_ALIAS_LOOKUP: dict[str, str] = {}
for _canonical, _aliases in FIELD_MAPPING.items():
    for _alias in _aliases:
        _ALIAS_LOOKUP[_alias.lower().strip()] = _canonical
    _ALIAS_LOOKUP[_canonical.lower().strip()] = _canonical

def normalize_key(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'[:\-_/\\]+', ' ', text)
    text = re.sub(r'\.+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def map_field(raw_key: str) -> Optional[str]:
    raw_norm = normalize_key(raw_key)
    if raw_norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[raw_norm]
    for alias, canonical in _ALIAS_LOOKUP.items():
        if normalize_key(alias) == raw_norm:
            return canonical
    for alias, canonical in _ALIAS_LOOKUP.items():
        norm_alias = normalize_key(alias)
        if len(norm_alias) >= 2 and (
            norm_alias == raw_norm
            or (len(raw_norm) >= 3 and norm_alias in raw_norm)
            or (len(norm_alias) >= 4 and raw_norm in norm_alias)
        ):
            return canonical
    return None

def fill_missing_with_defaults(extracted: dict) -> tuple[dict, list, list]:
    complete, found, defaulted = {}, [], []
    for field in FIELD_DEFAULTS:
        if field in extracted and extracted[field] is not None:
            complete[field] = extracted[field]
            found.append(field)
        else:
            complete[field] = FIELD_DEFAULTS[field]
            defaulted.append(field)
    return complete, found, defaulted

# -----------------------------
# Smart crop — field-aware using fuzzy matching
# -----------------------------
def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()

def smart_crop_fields(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    n = len(data['text'])

    lines = {}
    for i in range(n):
        text = data['text'][i].strip()
        if not text:
            continue
        ln = data['line_num'][i]
        if ln not in lines:
            lines[ln] = {"text": [], "coords": []}
        lines[ln]["text"].append(text)
        lines[ln]["coords"].append((
            data['left'][i], data['top'][i],
            data['width'][i], data['height'][i]
        ))

    matched_boxes = []
    for line in lines.values():
        line_text = " ".join(line["text"]).lower()
        norm_line = normalize_key(line_text)
        for alias in _ALIAS_LOOKUP.keys():
            norm_alias = normalize_key(alias)
            if len(norm_alias) < 3:
                continue
            if similar(norm_line, norm_alias) > 0.75 or norm_alias in norm_line:
                xs = [c[0] for c in line["coords"]]
                ys = [c[1] for c in line["coords"]]
                ws = [c[2] for c in line["coords"]]
                hs = [c[3] for c in line["coords"]]
                x_min = min(xs)
                y_min = min(ys)
                x_max = max(x + cw for x, cw in zip(xs, ws))
                y_max = max(y + ch for y, ch in zip(ys, hs))
                matched_boxes.append((x_min, y_min, x_max, y_max))
                break

    if not matched_boxes:
        return image

    pad = 40
    x_min = max(min(b[0] for b in matched_boxes) - pad, 0)
    y_min = max(min(b[1] for b in matched_boxes) - pad, 0)
    x_max = min(max(b[2] for b in matched_boxes) + pad, w)
    y_max = min(max(b[3] for b in matched_boxes) + pad, h)

    return image[y_min:y_max, x_min:x_max]

# -----------------------------
# Image preprocessing
# cropped_region: optional (x, y, w, h) from manual UI crop
# auto_crop: whether to run smart_crop_fields
# -----------------------------
def preprocess_image_for_ocr(
    image_bytes: bytes,
    crop_box: Optional[tuple] = None,
    auto_crop: bool = False
) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Manual crop from UI (takes priority)
    if crop_box is not None:
        x, y, cw, ch = crop_box
        img = img[y:y+ch, x:x+cw]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Auto smart crop (only if no manual crop and flag is True)
    if crop_box is None and auto_crop:
        gray = smart_crop_fields(gray)

    # Upscale if too small
    h, w = gray.shape
    if w < 1000:
        scale = 1000 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray   = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return thresh

# -----------------------------
# Value parser
# -----------------------------
def parse_value(canonical: str, raw_val: str) -> Optional[float]:
    raw_val = raw_val.strip()
    if canonical == "Gender":
        g = parse_gender(raw_val)
        if g is not None:
            return float(g)
        try:
            v = int(float(raw_val))
            if v in (0, 1):
                return float(v)
        except ValueError:
            pass
        return None
    clean = re.sub(r'[,\s]', '', raw_val)
    clean = re.sub(r'[^\d.\-]', '', clean)
    try:
        return float(clean)
    except ValueError:
        return None

# -----------------------------
# OCR text parser
# -----------------------------
def extract_values_from_ocr(text: str) -> dict:
    extracted = {}
    lines = text.split('\n')

    pat_colon  = re.compile(r'^(.+?)\s*[:=]\s*(.+?)\s*$', re.IGNORECASE)
    pat_space  = re.compile(r'^(.+?)\s+([\d,]+\.?\d*)\s*\S*\s*$', re.IGNORECASE)
    pat_gender = re.compile(r'^(.+?)\s+(male|female|m|f|ذكر|أنثى|انثى)\s*$', re.IGNORECASE)

    for line in lines:
        line = line.strip()
        if not line:
            continue
        line_lower = line.lower()
        if "date" in line_lower or "تاريخ" in line_lower:
            continue
        if re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', line):
            continue

        matched = False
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
            if canonical == "Age" and (val is None or not (0 < val < 120)):
                continue
            if val is not None and canonical not in extracted:
                extracted[canonical] = val
                matched = True
                break

        if not matched:
            tokens = line.split()
            for i in range(len(tokens)):
                for length in range(min(6, len(tokens) - i), 0, -1):
                    candidate_key = ' '.join(tokens[i:i + length])
                    canonical = map_field(candidate_key)
                    if not canonical or canonical in extracted:
                        continue
                    if canonical == "Age":
                        continue
                    for token in tokens[i + length:]:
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
# SHAP → Human-readable explanation
# -----------------------------
FEATURE_DISPLAY = {
    "Age":                        "العمر (Age)",
    "Gender":                     "الجنس (Gender)",
    "Total_Bilirubin":            "البيليروبين الكلي (Total Bilirubin)",
    "Direct_Bilirubin":           "البيليروبين المباشر (Direct Bilirubin)",
    "Alkaline_Phosphotase":       "الفوسفاتاز القلوي (ALP)",
    "Alamine_Aminotransferase":   "إنزيم ALT / SGPT",
    "Aspartate_Aminotransferase": "إنزيم AST / SGOT",
    "Total_Proteins":             "البروتين الكلي (Total Proteins)",
    "Albumin":                    "الألبومين (Albumin)",
    "Albumin_and_Globulin_Ratio": "نسبة الألبومين/الجلوبيولين (A/G Ratio)",
}

FEATURE_CLINICAL = {
    "Age":                        ("كلما زاد العمر زاد الخطر إحصائياً", "العمر الأصغر يُقلل الخطر إحصائياً"),
    "Gender":                     ("الذكور أكثر عرضة إحصائياً في هذا الموديل", "الإناث أقل عرضة إحصائياً"),
    "Total_Bilirubin":            ("ارتفاع البيليروبين يشير إلى ضعف وظائف الكبد في إزالة الفضلات", "البيليروبين الكلي ضمن النطاق الطبيعي"),
    "Direct_Bilirubin":           ("ارتفاع البيليروبين المباشر يشير إلى مشكلة في إفراز الكبد أو انسداد القنوات الصفراوية", "البيليروبين المباشر ضمن النطاق الطبيعي"),
    "Alkaline_Phosphotase":       ("ارتفاع ALP قد يشير إلى مشكلة في الكبد أو القنوات الصفراوية أو العظام", "ALP ضمن المستوى الطبيعي"),
    "Alamine_Aminotransferase":   ("ارتفاع ALT مؤشر رئيسي على تلف أو التهاب في خلايا الكبد", "ALT ضمن المستوى الطبيعي — الكبد لا يعاني من التهاب واضح"),
    "Aspartate_Aminotransferase": ("ارتفاع AST يدل على إجهاد الكبد أو العضلات وتلف الخلايا", "AST ضمن المستوى الطبيعي"),
    "Total_Proteins":             ("ارتفاع البروتين قد يعكس التهاباً مزمناً أو مرضاً مناعياً", "انخفاض البروتين الكلي قد يشير إلى ضعف في تصنيع الكبد للبروتينات"),
    "Albumin":                    ("ارتفاع الألبومين مؤشر جيد على وظيفة تصنيع الكبد", "انخفاض الألبومين يدل على ضعف وظيفة الكبد في تصنيع البروتينات الأساسية"),
    "Albumin_and_Globulin_Ratio": ("نسبة A/G مرتفعة نسبياً — مؤشر صحي", "انخفاض نسبة A/G قد يشير إلى ارتفاع الجلوبيولين أو انخفاض الألبومين"),
}

def build_shap_explanation(shap_dict: dict, input_values: dict) -> list:
    max_mag = max((abs(v) for v in shap_dict.values()), default=1.0)
    result = []
    for feature, shap_val in sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True):
        ratio = abs(shap_val) / max_mag if max_mag > 0 else 0
        direction = (
            "increases_risk" if shap_val > 0.01 else
            "decreases_risk" if shap_val < -0.01 else "neutral"
        )
        impact_level = "high" if ratio >= 0.6 else ("medium" if ratio >= 0.25 else "low")
        display = FEATURE_DISPLAY.get(feature, feature)
        clinical_high, clinical_low = FEATURE_CLINICAL.get(feature, ("", ""))
        patient_val = input_values.get(feature, "—")
        if direction == "increases_risk":
            direction_ar  = "🔴 يرفع خطر الإصابة بمرض الكبد"
            clinical_note = clinical_high
        elif direction == "decreases_risk":
            direction_ar  = "🟢 يخفض خطر الإصابة بمرض الكبد"
            clinical_note = clinical_low
        else:
            direction_ar  = "⚪ تأثير محايد على النتيجة"
            clinical_note = ""
        impact_ar = {"high": "تأثير قوي ⬆️", "medium": "تأثير متوسط", "low": "تأثير ضعيف"}[impact_level]
        result.append({
            "feature":        feature,
            "display_name":   display,
            "patient_value":  patient_val,
            "shap_value":     round(float(shap_val), 6),
            "direction":      direction,
            "impact_level":   impact_level,
            "explanation_ar": f"{display} — قيمة المريض: {patient_val} | {direction_ar} | {impact_ar} | {clinical_note}",
        })
    return result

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
        * { box-sizing: border-box; }
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f6f8; }
        h2 { color: #2c3e50; text-align: center; }

        form {
            display: grid; grid-template-columns: repeat(2, 1fr);
            gap: 10px 20px; background-color: #fff; padding: 20px;
            border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            max-width: 600px; margin: 0 auto;
        }
        form label { font-weight: bold; }
        form input { padding: 5px; border-radius: 5px; border: 1px solid #ccc; }
        form button {
            grid-column: 1 / -1; padding: 10px; background-color: #3498db;
            color: #fff; border: none; border-radius: 8px; cursor: pointer; font-size: 16px;
        }
        form button:hover { background-color: #2980b9; }

        .result-card {
            background-color: #fff; padding: 15px; margin-top: 20px;
            border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            max-width: 820px; margin-left: auto; margin-right: auto;
        }
        .plot-container {
            margin-top: 20px; background-color: #fff; padding: 15px;
            border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            margin-left: auto; margin-right: auto; text-align: center;
        }
        .plot-container h3 { margin-top: 0; }
        .plot-container iframe, .plot-container img {
            border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.1);
            max-width: 100%; height: auto; display: block;
            margin-left: auto; margin-right: auto;
        }
        .plot-container iframe { width: 100%; height: 200px; }
        .plot-container img { margin-top: 20px; height: auto; }

        /* ── OCR Section ── */
        .ocr-section {
            background-color: #fff; padding: 20px; border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1); max-width: 680px; margin: 20px auto;
        }
        .ocr-section h3 { color: #2c3e50; margin-top: 0; }
        .upload-area {
            border: 2px dashed #3498db; border-radius: 8px; padding: 20px;
            text-align: center; cursor: pointer; background-color: #f0f7ff; transition: background 0.2s;
        }
        .upload-area:hover { background-color: #dceefb; }
        .upload-area input[type=file] { display: none; }
        .upload-area label { cursor: pointer; font-size: 15px; color: #3498db; font-weight: bold; }

        /* ── Crop Tool ── */
        .crop-wrapper {
            position: relative; display: inline-block;
            margin-top: 12px; cursor: crosshair;
            border: 2px solid #3498db; border-radius: 6px; overflow: hidden;
            max-width: 100%;
        }
        .crop-wrapper img { display: block; max-width: 100%; user-select: none; }
        #crop-selection {
            position: absolute; border: 2px dashed #e74c3c;
            background: rgba(231, 76, 60, 0.08); pointer-events: none; display: none;
        }
        .crop-toolbar {
            display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; align-items: center;
        }
        .crop-btn {
            padding: 7px 14px; border: none; border-radius: 6px;
            cursor: pointer; font-size: 13px; font-weight: bold;
        }
        .crop-btn.confirm { background: #27ae60; color: #fff; }
        .crop-btn.confirm:hover { background: #219a52; }
        .crop-btn.reset  { background: #e74c3c; color: #fff; }
        .crop-btn.reset:hover  { background: #c0392b; }
        .crop-hint { font-size: 12px; color: #888; }

        #ocr-btn {
            margin-top: 12px; width: 100%; padding: 10px; background-color: #27ae60;
            color: #fff; border: none; border-radius: 8px; cursor: pointer; font-size: 15px;
        }
        #ocr-btn:hover { background-color: #219a52; }
        #ocr-btn:disabled { background-color: #aaa; cursor: not-allowed; }

        .ocr-result {
            margin-top: 15px; padding: 12px; background-color: #f9f9f9;
            border-radius: 8px; border: 1px solid #ddd; font-size: 13px;
        }
        .ocr-result h4 { margin: 0 0 8px 0; color: #2c3e50; }
        .ocr-result table { width: 100%; border-collapse: collapse; }
        .ocr-result td, .ocr-result th { padding: 5px 10px; border: 1px solid #ddd; text-align: left; }
        .ocr-result th { background: #eaf2fb; }
        .missing-field { color: #e74c3c; font-style: italic; }
        .found-field { color: #27ae60; }
        .fill-btn {
            margin-top: 10px; width: 100%; padding: 9px; background-color: #8e44ad;
            color: #fff; border: none; border-radius: 8px; cursor: pointer; font-size: 14px;
        }
        .fill-btn:hover { background-color: #7d3c98; }
        .spinner { display: none; text-align: center; margin-top: 10px; color: #555; }

        /* ── SHAP cards ── */
        .pred-box {
            padding: 14px 18px; border-radius: 10px; font-size: 15px;
            font-weight: bold; text-align: center; margin-bottom: 14px;
        }
        .pred-box.disease    { background:#fde8e8; color:#c0392b; border:2px solid #e74c3c; }
        .pred-box.no-disease { background:#e8f8ee; color:#1e8449; border:2px solid #27ae60; }
        .shap-card {
            display: flex; align-items: flex-start; gap: 12px;
            padding: 10px 14px; margin-bottom: 8px; border-radius: 8px;
            border-left: 5px solid #ccc; background: #fafafa; font-size: 13px;
        }
        .shap-card.high.risk   { border-left-color: #e74c3c; background: #fff5f5; }
        .shap-card.high.safe   { border-left-color: #27ae60; background: #f0fff5; }
        .shap-card.medium.risk { border-left-color: #e67e22; background: #fffaf0; }
        .shap-card.medium.safe { border-left-color: #2ecc71; background: #f5fff8; }
        .shap-card.low         { border-left-color: #95a5a6; background: #f9f9f9; }
        .shap-badge { min-width: 36px; text-align: center; font-size: 20px; padding-top: 2px; }
        .shap-body  { flex: 1; }
        .shap-title { font-weight: bold; color: #2c3e50; margin-bottom: 3px; }
        .shap-meta  { color: #777; font-size: 12px; margin-bottom: 2px; }
        .shap-note  { color: #444; margin-top: 4px; line-height: 1.5; }
    </style>
</head>
<body>
    <h2>ILPD Liver Disease Predictor</h2>

    <!-- ===== OCR Upload Section ===== -->
    <div class="ocr-section">
        <h3>📷 رفع صورة التحليل (OCR)</h3>
        <p style="color:#555;font-size:14px;">ارفع صورة التحليل — يمكنك تحديد منطقة القص يدوياً قبل الإرسال (اختياري).</p>

        <div class="upload-area" id="upload-trigger">
            <label for="ocr-file-input">اضغط هنا لاختيار صورة التحليل</label>
            <input type="file" id="ocr-file-input" accept="image/*">
        </div>

        <!-- Crop tool — hidden until image loaded -->
        <div id="crop-section" style="display:none;">
            <div class="crop-wrapper" id="crop-wrapper">
                <img id="crop-img" src="" alt="صورة التحليل" draggable="false">
                <div id="crop-selection"></div>
            </div>
            <div class="crop-toolbar">
                <button class="crop-btn confirm" id="confirm-crop-btn" style="display:none;">✂️ تأكيد القص</button>
                <button class="crop-btn reset"   id="reset-crop-btn"   style="display:none;">↺ إلغاء القص</button>
                <span class="crop-hint" id="crop-hint">اسحب على الصورة لتحديد المنطقة التي تريد قصها (اختياري)</span>
            </div>
            <div id="crop-preview-row" style="display:none;margin-top:10px;">
                <p style="font-size:12px;color:#888;margin:0 0 4px;">المنطقة المختارة:</p>
                <img id="crop-preview-img" src="" style="max-width:100%;border:1px solid #ddd;border-radius:6px;">
            </div>
        </div>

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

    <!-- ===== Result Card ===== -->
    <div class="result-card" id="result-card" style="display:none;">
        <h3>Prediction Result</h3>
        <div id="prediction-summary"></div>
        <hr style="border:none;border-top:1px solid #eee;margin:12px 0;">
        <h4 style="margin-bottom:6px;">📊 تفسير النتيجة — SHAP Explanation</h4>
        <p style="font-size:12px;color:#888;margin:0 0 10px;">
            مرتبة من الأكثر تأثيراً إلى الأقل &nbsp;|&nbsp; 🔴 يرفع الخطر &nbsp; 🟢 يخفض الخطر
        </p>
        <div id="shap-cards"></div>
        <details style="margin-top:12px;">
            <summary style="cursor:pointer;color:#bbb;font-size:12px;">عرض القيم الخام (raw JSON)</summary>
            <pre id="result" style="font-size:11px;overflow:auto;max-height:260px;
                 background:#f9f9f9;padding:10px;border-radius:6px;margin-top:6px;"></pre>
        </details>
    </div>

    <div class="plot-container" id="plots" style="display:none;">
        <h3>SHAP Force Plot</h3>
        <iframe id="shap-force" src=""></iframe>
        <h3>SHAP Bar Plot</h3>
        <img id="shap-bar" src="" alt="SHAP bar plot">
    </div>

    <script>
    // =========================================================
    //  OCR + Crop Logic
    // =========================================================
    let ocrExtracted  = {};
    let originalFile  = null;   // the raw File object
    let cropBox       = null;   // {x, y, w, h} in original image pixels — null = no crop
    let isDragging    = false;
    let dragStart     = {x: 0, y: 0};

    const fileInput     = document.getElementById('ocr-file-input');
    const cropSection   = document.getElementById('crop-section');
    const cropWrapper   = document.getElementById('crop-wrapper');
    const cropImg       = document.getElementById('crop-img');
    const cropSel       = document.getElementById('crop-selection');
    const confirmCropBtn= document.getElementById('confirm-crop-btn');
    const resetCropBtn  = document.getElementById('reset-crop-btn');
    const cropHint      = document.getElementById('crop-hint');
    const cropPreviewRow= document.getElementById('crop-preview-row');
    const cropPreviewImg= document.getElementById('crop-preview-img');
    const ocrBtn        = document.getElementById('ocr-btn');
    const ocrResultDiv  = document.getElementById('ocr-result');
    const ocrTableBody  = document.getElementById('ocr-table-body');
    const fillFormBtn   = document.getElementById('fill-form-btn');
    const ocrSpinner    = document.getElementById('ocr-spinner');

    const ALL_FIELDS = [
        "Age","Gender","Total_Bilirubin","Direct_Bilirubin",
        "Alkaline_Phosphotase","Alamine_Aminotransferase",
        "Aspartate_Aminotransferase","Total_Proteins",
        "Albumin","Albumin_and_Globulin_Ratio"
    ];

    // ── Load image into crop tool ──
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;
        originalFile = file;
        cropBox      = null;
        cropSel.style.display = 'none';
        confirmCropBtn.style.display = 'none';
        resetCropBtn.style.display   = 'none';
        cropPreviewRow.style.display = 'none';
        cropHint.textContent = 'اسحب على الصورة لتحديد المنطقة التي تريد قصها (اختياري)';

        const reader = new FileReader();
        reader.onload = (ev) => {
            cropImg.src = ev.target.result;
            cropSection.style.display = 'block';
            ocrBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    });

    // ── Drag-to-select on the crop image ──
    function getRelativePos(e, el) {
        const rect = el.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return {
            x: Math.max(0, Math.min(clientX - rect.left, rect.width)),
            y: Math.max(0, Math.min(clientY - rect.top,  rect.height))
        };
    }

    cropWrapper.addEventListener('mousedown',  startDrag);
    cropWrapper.addEventListener('touchstart', startDrag, {passive: true});

    function startDrag(e) {
        if (e.target === confirmCropBtn || e.target === resetCropBtn) return;
        isDragging = true;
        dragStart  = getRelativePos(e, cropWrapper);
        cropSel.style.left   = dragStart.x + 'px';
        cropSel.style.top    = dragStart.y + 'px';
        cropSel.style.width  = '0px';
        cropSel.style.height = '0px';
        cropSel.style.display = 'block';
        confirmCropBtn.style.display = 'none';
        resetCropBtn.style.display   = 'none';
        cropPreviewRow.style.display = 'none';
        cropBox = null;
    }

    document.addEventListener('mousemove',  moveDrag);
    document.addEventListener('touchmove',  moveDrag, {passive: true});

    function moveDrag(e) {
        if (!isDragging) return;
        const pos = getRelativePos(e, cropWrapper);
        const x = Math.min(pos.x, dragStart.x);
        const y = Math.min(pos.y, dragStart.y);
        const w = Math.abs(pos.x - dragStart.x);
        const h = Math.abs(pos.y - dragStart.y);
        cropSel.style.left   = x + 'px';
        cropSel.style.top    = y + 'px';
        cropSel.style.width  = w + 'px';
        cropSel.style.height = h + 'px';
    }

    document.addEventListener('mouseup',  endDrag);
    document.addEventListener('touchend', endDrag);

    function endDrag(e) {
        if (!isDragging) return;
        isDragging = false;

        const selW = parseFloat(cropSel.style.width  || 0);
        const selH = parseFloat(cropSel.style.height || 0);

        if (selW < 10 || selH < 10) {
            cropSel.style.display = 'none';
            return;
        }

        confirmCropBtn.style.display = 'inline-block';
        resetCropBtn.style.display   = 'inline-block';
        cropHint.textContent = 'اضغط "تأكيد القص" لاستخدام هذه المنطقة، أو "إلغاء" لاستخدام الصورة كاملة.';
    }

    // ── Confirm crop: compute pixel coords in the original image ──
    confirmCropBtn.addEventListener('click', () => {
        const displayW = cropImg.clientWidth;
        const displayH = cropImg.clientHeight;
        const natW     = cropImg.naturalWidth;
        const natH     = cropImg.naturalHeight;

        const scaleX = natW / displayW;
        const scaleY = natH / displayH;

        const selX = parseFloat(cropSel.style.left);
        const selY = parseFloat(cropSel.style.top);
        const selW = parseFloat(cropSel.style.width);
        const selH = parseFloat(cropSel.style.height);

        cropBox = {
            x: Math.round(selX * scaleX),
            y: Math.round(selY * scaleY),
            w: Math.round(selW * scaleX),
            h: Math.round(selH * scaleY)
        };

        // Show cropped preview using canvas
        const canvas = document.createElement('canvas');
        canvas.width  = selW;
        canvas.height = selH;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(
            cropImg,
            cropBox.x, cropBox.y, cropBox.w, cropBox.h,
            0, 0, selW, selH
        );
        cropPreviewImg.src = canvas.toDataURL('image/jpeg');
        cropPreviewRow.style.display = 'block';

        cropHint.textContent = '✅ سيتم استخدام المنطقة المحددة عند الإرسال.';
        confirmCropBtn.style.display = 'none';
    });

    // ── Reset crop ──
    resetCropBtn.addEventListener('click', () => {
        cropBox = null;
        cropSel.style.display    = 'none';
        cropPreviewRow.style.display = 'none';
        confirmCropBtn.style.display = 'none';
        resetCropBtn.style.display   = 'none';
        cropHint.textContent = 'اسحب على الصورة لتحديد المنطقة التي تريد قصها (اختياري)';
    });

    // ── OCR button ──
    ocrBtn.addEventListener('click', async () => {
        if (!originalFile) return;
        ocrBtn.disabled = true;
        ocrSpinner.style.display = 'block';
        ocrResultDiv.style.display = 'none';

        const formData = new FormData();
        formData.append('file', originalFile);
        if (cropBox) {
            formData.append('crop_x', cropBox.x);
            formData.append('crop_y', cropBox.y);
            formData.append('crop_w', cropBox.w);
            formData.append('crop_h', cropBox.h);
        }

        try {
            const response = await fetch('/ocr-extract', { method: 'POST', body: formData });
            const json = await response.json();
            ocrExtracted = json.complete_values || {};
            const foundFields    = json.fields_found     || [];
            const defaultedFields= json.fields_defaulted || [];
            const defaultValues  = json.default_values_used || {};

            ocrTableBody.innerHTML = '';
            ALL_FIELDS.forEach(field => {
                const tr = document.createElement('tr');
                const isFound = foundFields.includes(field);
                const val = isFound
                    ? json.extracted_values[field]
                    : (defaultedFields.includes(field) ? defaultValues[field] : '-');
                const statusClass = isFound ? 'found-field' : 'missing-field';
                const statusText  = isFound
                    ? '✅ تم الاستخراج'
                    : `⚠️ قيمة افتراضية (${defaultValues[field]})`;
                tr.innerHTML = `<td>${field}</td><td>${val}</td><td class="${statusClass}">${statusText}</td>`;
                ocrTableBody.appendChild(tr);
            });
            ocrResultDiv.style.display = 'block';
        } catch (err) {
            alert('حدث خطأ: ' + err.message);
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
        form.scrollIntoView({ behavior: 'smooth' });
    });

    // =========================================================
    //  Prediction + SHAP rendering
    // =========================================================
    const form       = document.getElementById("patient-form");
    const resultEl   = document.getElementById("result");
    const resultCard = document.getElementById("result-card");
    const shapBar    = document.getElementById("shap-bar");
    const shapForce  = document.getElementById("shap-force");
    const plotsDiv   = document.getElementById("plots");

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

        // ── Prediction summary banner ──
        const probPct = (json.probability_liver_disease * 100).toFixed(1);
        const isDisease = json.prediction === 1;
        document.getElementById('prediction-summary').innerHTML = `
            <div class="pred-box ${isDisease ? 'disease' : 'no-disease'}">
                ${isDisease
                    ? '🔴 النتيجة: احتمال وجود مرض كبد'
                    : '🟢 النتيجة: لا يوجد مؤشر واضح على مرض الكبد'}
                <br>
                <span style="font-size:13px;font-weight:normal;">
                    احتمالية الإصابة: <strong>${probPct}%</strong>
                    &nbsp;|&nbsp; ${json.meaning}
                </span>
            </div>`;

        // ── SHAP cards ──
        const cards = document.getElementById('shap-cards');
        cards.innerHTML = '';
        const explanations = json.explanation_human_readable || [];
        explanations.forEach(item => {
            const isRisk = item.direction === 'increases_risk';
            const isSafe = item.direction === 'decreases_risk';
            const badge  = isRisk ? '🔴' : (isSafe ? '🟢' : '⚪');
            const riskClass = isRisk ? 'risk' : (isSafe ? 'safe' : '');
            const parts  = item.explanation_ar.split('|').map(s => s.trim());

            const card = document.createElement('div');
            card.className = `shap-card ${item.impact_level} ${riskClass}`;
            card.innerHTML = `
                <div class="shap-badge">${badge}</div>
                <div class="shap-body">
                    <div class="shap-title">${item.display_name}</div>
                    <div class="shap-meta">
                        قيمة المريض: <strong>${item.patient_value}</strong>
                        &nbsp;&nbsp;|&nbsp;&nbsp;
                        SHAP: <code>${item.shap_value}</code>
                        &nbsp;&nbsp;|&nbsp;&nbsp;
                        ${parts[2] || ''}
                    </div>
                    <div class="shap-note">${parts[3] || ''}</div>
                </div>`;
            cards.appendChild(card);
        });

        // Raw JSON
        resultEl.textContent = JSON.stringify(json, null, 2);
        resultCard.style.display = "block";
        resultCard.scrollIntoView({ behavior: 'smooth' });

        // Plots
        shapForce.src = json.shap_force_html_path;
        shapBar.src   = json.shap_bar_plot;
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
async def ocr_extract(
    file:   UploadFile = File(...),
    crop_x: Optional[int] = None,
    crop_y: Optional[int] = None,
    crop_w: Optional[int] = None,
    crop_h: Optional[int] = None,
):
    image_bytes = await file.read()

    # Build crop_box if all coords provided
    crop_box = None
    if all(v is not None for v in [crop_x, crop_y, crop_w, crop_h]):
        crop_box = (crop_x, crop_y, crop_w, crop_h)

    # Preprocess — manual crop takes priority, then auto smart crop as fallback
    processed_img = preprocess_image_for_ocr(
        image_bytes,
        crop_box=crop_box,
        auto_crop=(crop_box is None)  # use smart crop only when no manual crop given
    )

    # Try multiple PSM modes and pick best
    configs = ["--psm 6", "--psm 4", "--psm 11"]
    best_extracted, best_raw_text, best_count = {}, "", 0

    for cfg in configs:
        try:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg, lang="eng+ara")
        except Exception:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg)

        extracted = extract_values_from_ocr(raw_text)
        if len(extracted) > best_count:
            best_count    = len(extracted)
            best_extracted = extracted
            best_raw_text  = raw_text

    complete_values, found_fields, defaulted_fields = fill_missing_with_defaults(best_extracted)

    return {
        "complete_values":    complete_values,
        "extracted_values":   best_extracted,
        "fields_found":       found_fields,
        "fields_defaulted":   defaulted_fields,
        "default_values_used":{f: FIELD_DEFAULTS[f] for f in defaulted_fields},
        "raw_ocr_text":       best_raw_text,
    }

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: PatientData):
    df_raw = pd.DataFrame([data.dict()])

    X_processed = model.named_steps["preprocessor"].transform(df_raw)
    pred  = booster.predict(X_processed)[0]
    proba = booster.predict_proba(X_processed)[0, 1]

    shap_values = explainer.shap_values(X_processed)
    shap_vec    = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
    shap_dict   = dict(zip(df_raw.columns, shap_vec))

    # Bar plot
    bar_path = os.path.join(PLOT_DIR, "shap_bar_plot.png")
    plt.figure(figsize=(8, 5))
    plt.barh(df_raw.columns, shap_vec)
    plt.xlabel("SHAP value")
    plt.title("Feature importance (SHAP)")
    plt.tight_layout()
    plt.savefig(bar_path)
    plt.close()

    # Force plot
    force_html_path = os.path.join(PLOT_DIR, "shap_force_plot.html")
    force_plot = shap.force_plot(explainer.expected_value, shap_vec, df_raw, matplotlib=False)
    shap.save_html(force_html_path, force_plot)

    # Human-readable SHAP explanation
    shap_explanation = build_shap_explanation(shap_dict, data.dict())

    return {
        "prediction":                  int(pred),
        "probability_liver_disease":   float(proba),
        "meaning":                     "1 = Liver disease, 0 = No disease",
        "explanation":                 shap_dict,
        "explanation_human_readable":  shap_explanation,
        "shap_bar_plot":               "/" + bar_path,
        "shap_force_html_path":        "/plots/shap_force_plot.html",
    }

# -----------------------------
# Serve plots folder
# -----------------------------
from fastapi.staticfiles import StaticFiles
app.mount("/plots", StaticFiles(directory=PLOT_DIR), name="plots")
