# -*- coding: utf-8 -*-
"""
Utilities for Actual Performance & Causal Insights (refactored)

- Clean imports & typing
- Deterministic helpers (pure functions where possible)
- Robust I/O & value checks
- Clear structure for reuse by other modules
"""
from __future__ import annotations
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import json
import re
import numpy as np
import pandas as pd
from datetime import datetime, date
from scipy.stats import percentileofscore
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
try:
    from xgboost import XGBRegressor  # type: ignore
    HAS_XGBOOST = True
except Exception:  # pragma: no cover
    HAS_XGBOOST = False
# --- Project configs / helpers ---
from modules.module4_actual_performance.m4_config.config_kbza import (  # type: ignore
    AVAIALBLE_TERMS,
    BENCHMARKS,
    PCT_BENCHMARKS,
    TREND_TEMPLATES,
)
from modules.module1_causal_graph.m1_utils.utils_main import drop_perfectly_correlated

# =========================
# Constants
# =========================

CATEGORIES: List[str] = ["Academics", "S, E & Wellbeing", "Health"]
HEALTH_SUBJECTS = {"Weight", "BMI", "WHO_Zscore", "Height", "Vision_Level"}
COLMAP_PATH: str = "./result/kbza/metadata/column_mappings.csv"
FEATURE_SUMMARY_PATH: str = "./result/kbza/metadata/feature_summary.xlsx"

NUMYEAR_ANY = re.compile(r"_(\d{4})(?=(_|$))", re.IGNORECASE)   # _2324/_2425/_2025
TERM_ANY = re.compile(r"_(?:term)\s*\d+(?=(_|$))", re.IGNORECASE)

# =========================
# Small helpers (pure)
# =========================

def _i(x: Any) -> str:
    return f"<i>{x}</i>"

def _norm_cat(s: str) -> str:
    """Normalize category string for robust matching (lowercase alpha only)."""
    return "".join(ch for ch in str(s).lower() if ch.isalpha())

def _to_float_or_none(x: Any) -> Optional[float]:
    """Convert to float if possible; return None on failure or non-finite."""
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None

def _invert_percentile(p: float) -> float:
    """Map larger-is-better percentile to 'gap' style if needed."""
    return max(0.0, min(100.0, 100.0 - p))

def _safe_axis(axis: Dict[str, float]) -> Dict[str, float]:
    """Guarantee a valid axis for plotting/prediction."""
    ymin = float(axis.get("ymin", 0.0))
    ymax = float(axis.get("ymax", 100.0))
    if not np.isfinite(ymin) or not np.isfinite(ymax) or ymax <= ymin:
        return {"ymin": 0.0, "ymax": 100.0}
    return {"ymin": ymin, "ymax": ymax}

def _explode_feature_list(series: pd.Series) -> List[str]:
    """Split mixed separators into a flat list of feature names."""
    parts: List[str] = []
    for s in series.dropna().astype(str).tolist():
        parts.extend(re.split(r"[,\|;、，/]+", s))
    return [c.strip() for c in parts if c.strip()]

def _subject_key(name: str) -> str:
    """Normalize subject/feature name to its 'core' key (remove year & term suffixes)."""
    s = str(name).strip()
    s = s.replace("-", " ").replace("/", " ")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = NUMYEAR_ANY.sub("", s)
    s = TERM_ANY.sub("", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s

def _sort_terms(terms: List[str]) -> List[str]:
    """
    Robust term sorter: supports 'Term1/Term2', '2023_Term1', dates like '2024-06', etc.
    Fallback: lexical.
    """
    def key(t: str):
        m = re.search(r'(\d{4})[-_/]?(?:Term)?(\d+)?', t) or re.search(r'Term\s*(\d+)', t, re.I)
        if m:
            nums = [int(g) for g in m.groups() if g and str(g).isdigit()]
            return (*nums, t)
        return (9999, 99, t)
    return sorted(terms, key=key)

# =========================
# I/O & dataset preparation
# =========================

def load_kbza_trend(data_path: str | Path, fillna: str = "median") -> Tuple[pd.DataFrame, pd.DataFrame, None, None, List[str]]:
    """
    Load cohort CSV, clean, impute, and drop perfectly-correlated columns.

    Returns:
        causal_df: dataframe for causal graph (columns dropped by correlation)
        df:         original cleaned dataframe (before drop)
        None, None: placeholders for compatibility
        dropped_cols: list of columns removed for perfect correlation
    """
    df = pd.read_csv(data_path)

    # Gender normalization -> numeric {0,1}
    if "Gender" in df.columns:
        unique_vals = set(df["Gender"].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            df["Gender"] = (
                df["Gender"].astype(str).str.strip().str.lower()
                .replace({"f": 0, "female": 0, "m": 1, "male": 1})
            )
            df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")

    # Remove noisy/PII-like columns
    df = df.drop(columns=[c for c in df.columns if c.lower() in {"email"}], errors="ignore")

    # Drop constant columns
    df = df.loc[:, df.nunique(dropna=False) > 1]

    # Numeric conversion (exclude ID/Name fields)
    exclude_cols = {"DOB", "Name", "Surname"}
    df = df.apply(lambda col: pd.to_numeric(col, errors="coerce") if col.name not in exclude_cols else col)

    # Missing values (numeric only)
    df_fill = df.copy()
    if fillna is not None:
        numeric_df = df_fill.select_dtypes(include=[np.number])
        if fillna == "linear":
            numeric_df = numeric_df.interpolate(method="linear", limit_direction="both")
        elif fillna == "ffill":
            numeric_df = numeric_df.ffill()
        elif fillna == "bfill":
            numeric_df = numeric_df.bfill()
        elif fillna == "median":
            if numeric_df.isna().values.any():
                numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))
        else:
            raise ValueError(f"Unknown fillna method: {fillna}")
        df_fill[numeric_df.columns] = numeric_df

    # Drop perfectly correlated columns (for causal graph)
    df_fill, dropped_cols = drop_perfectly_correlated(df_fill)
    causal_df = df.drop(columns=dropped_cols, errors="ignore") if dropped_cols else df.copy()

    return causal_df, df, None, None, dropped_cols


def locate_coeff(dataset: str, grade: str, root: str = ".") -> Path:
    """
    Locate the coefficient (edge list) CSV file for a given dataset and grade.
    Pattern: result/{dataset}/graphs/grade_level/{grade}_*_revised.csv
    """
    base = Path(root) / "result" / dataset / "graphs" / "grade_level"
    coeff_file = next(base.glob(f"{grade}_*_revised.csv"), None)
    if coeff_file and coeff_file.exists():
        return coeff_file
    raise FileNotFoundError(f"No coeff .csv found under {base} for grade='{grade}'.")


def get_available_subjects(student_grade: str, category: str, summary_path: str) -> List[str]:
    """
    Return available subjects from feature summary Excel for a given grade & category.
    """
    grade_map: Dict[str, List[str]] = {
        "KG": ["KG1", "KG2"],
        "CYCLE1": [f"G{i}" for i in range(1, 6)],
        "CYCLE2": [f"G{i}" for i in range(6, 9)],
        "CYCLE3": [f"G{i}" for i in range(9, 13)],
    }

    mapped_grade: Optional[str] = None
    for section, grades in grade_map.items():
        if student_grade in grades:
            mapped_grade = section
            break
    if mapped_grade is None:
        raise ValueError(f"Unrecognized student grade: {student_grade}")

    df = pd.read_excel(summary_path, sheet_name=category)
    subjects = df[df["Grade"] == mapped_grade]["Subject"].dropna().astype(str).tolist()
    return subjects

# =========================
# Percentiles / ranks
# =========================

def extract_time_label(colname: str) -> str:
    """Human-readable label for a column name with term/year suffixes."""
    for suffix in ["_Term1", "_Term2", "_Term3"]:
        if colname.endswith(suffix):
            return colname.split("_")[-2] + "-" + suffix.replace("_", " ")  # e.g., 2324 Term 1
    if colname.endswith(("_2324", "_2425")):
        return "Year " + colname.split("_")[-1]
    return "Static"


def get_percentile_rankings(df: pd.DataFrame, student_id: str, subject: str, column_summary_path: str) -> "OrderedDict[str, Dict[str, float]]":
    """
    Generate term-wise JSON-ready results:
      - 'raw_score'
      - 'percentile' (rank-style Top-x: smaller=better, clamped to [1,100])
      Labels: Term / Year / Most Recent
    """
    col_df = pd.read_csv(column_summary_path)

    raw_list = (
        col_df.loc[col_df["Subject"] == subject, "Feature_in_Dot"]
        .dropna().astype(str).tolist()
    )
    matched_cols = _explode_feature_list(pd.Series(raw_list))
    if not matched_cols:
        raise ValueError(f"No columns found for subject '{subject}'.")

    def extract_term(colname: str) -> str:
        for suffix in AVAIALBLE_TERMS:
            if colname.endswith(suffix):
                return suffix.replace("_", "-").replace("Term", "Term ")
        m = re.search(r"_(\d{4})$", colname)
        if m:
            return f"Year {m.group(1)}"
        return "Most Recent"

    matched_cols.sort()
    student_id_str = str(student_id)
    student_ids = df["Student_ID"].astype(str)

    result: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
    for col in matched_cols:
        if col not in df.columns:
            continue

        term_label = extract_term(col)
        scores = pd.to_numeric(df[col], errors="coerce").dropna()
        if scores.empty or student_id_str not in set(student_ids):
            continue

        srow = df.loc[student_ids == student_id_str, col]
        if srow.empty:
            continue
        student_score = pd.to_numeric(srow.iloc[0], errors="coerce")
        if pd.isna(student_score):
            continue

        pct_good = float(percentileofscore(scores.values.tolist(), float(student_score), kind="mean"))
        rank_pct = min(100.0, max(1.0, round(101.0 - pct_good, 1)))

        result[term_label] = {
            "raw_score": float(student_score),
            "percentile": float(rank_pct),
        }
    return result


def get_termwise_percentiles(df: pd.DataFrame, student_id: str, subject: str, column_summary_path: str) -> "OrderedDict[str, float]":
    """
    Returns OrderedDict {term: topx}, where 'topx' is a rank-style Top-x percentile (smaller = better).
    """
    col_map = pd.read_csv(column_summary_path)
    matched_cols = col_map[col_map["Subject"] == subject]["Feature_in_Dot"].dropna().tolist()
    matched_cols = _explode_feature_list(pd.Series(matched_cols))
    matched_cols.sort()

    df_ids = df["Student_ID"].astype(str)
    student_id_str = str(student_id)
    term_pct: "OrderedDict[str, float]" = OrderedDict()

    def extract_term_label(colname: str) -> str:
        for suffix in AVAIALBLE_TERMS:
            if colname.endswith(suffix):
                return suffix.replace("_", "-").replace("Term", "Term ")
        m = re.search(r"_(\d{4})$", colname)
        if m:
            return f"Year {m.group(1)}"
        return "Most Recent"

    for col in matched_cols:
        if col not in df.columns or student_id_str not in df_ids.values:
            continue
        student_row = df[df_ids == student_id_str]
        if student_row.empty or pd.isna(student_row[col].values[0]):
            continue

        student_score = pd.to_numeric(student_row[col].values[0], errors="coerce")
        scores = pd.to_numeric(df[col], errors="coerce").dropna()
        if pd.isna(student_score) or scores.empty:
            continue

        pct_good = float(percentileofscore(scores, float(student_score), kind="mean"))
        topx = float(max(1.0, min(100.0, round(101.0 - pct_good, 1))))

        term_label = extract_term_label(col)
        term_pct[term_label] = topx

    return term_pct


def get_yearly_or_static_percentiles(df: pd.DataFrame, student_id: str, subject: str, column_summary_path: str) -> "OrderedDict[str, float]":
    """
    Yearly/single-point Top-x series for internal trend logic, labels use 'Year ####' or 'Most Recent'.
    """
    col_map = pd.read_csv(column_summary_path)
    matched_cols = col_map[col_map["Subject"] == subject]["Feature_in_Dot"].dropna().tolist()
    matched_cols = _explode_feature_list(pd.Series(matched_cols))

    df_ids = df["Student_ID"].astype(str)
    student_id_str = str(student_id)
    term_pct: "OrderedDict[str, float]" = OrderedDict()

    for col in matched_cols:
        if col not in df.columns or student_id_str not in df_ids.values:
            continue
        student_row = df[df_ids == student_id_str]
        if student_row.empty or pd.isna(student_row[col].values[0]):
            continue

        student_score = _to_float_or_none(student_row[col].values[0])
        scores = pd.to_numeric(df[col], errors="coerce").dropna()
        if student_score is None or scores.empty:
            continue

        pct_good = float(percentileofscore(scores, float(student_score), kind="mean"))
        topx = float(max(1.0, min(100.0, round(101.0 - pct_good, 1))))

        term_label = f"Year {col.split('_')[-1]}" if col.endswith(("_2324", "_2425")) else "Most Recent"
        term_pct[term_label] = topx

    return term_pct


def get_parents_termwise_percentiles(df: pd.DataFrame, student_id: str, parents: List[str], column_summary_path: str) -> Dict[str, Dict[str, Any]]:
    """
    For each parent subject, compute its termwise Top-x percentiles and label whether
    it's termly or yearly/static series.
    """
    result: Dict[str, Dict[str, Any]] = {}
    for p in parents:
        termwise = get_termwise_percentiles(df, student_id, p, column_summary_path)
        if termwise:
            keys = list(termwise.keys())
            p_type = "static_or_yearly" if (any(str(k).startswith("Year") for k in keys) or "Most Recent" in keys) else "termly"
            result[p] = {"values": termwise, "type": p_type}
    return result

# =========================
# Prediction
# =========================

def predict_next_term_score(
    termwise_scores: "OrderedDict[str, Dict[str, float]]",
    model_type: str = "quantile",
    raw_axis: Optional[Dict[str, float]] = None,
    pct_axis: Optional[Dict[str, float]] = None,
    quantile: float = 0.5,
) -> Dict[str, Any]:
    """
    Predict next term's raw score and percentile using historical data.
    Supports: linear, random_forest, xgboost, quantile (default).
    """
    valid_terms: List[str] = []
    term_labels: List[str] = []
    raw_values: List[float] = []
    percentile_values: List[float] = []

    for term, val in termwise_scores.items():
        if isinstance(val, dict) and "raw_score" in val and "classroom performance" in val:
            if val["raw_score"] is not None and val["classroom performance"] is not None:
                term_labels.append(term)
                raw_values.append(float(val["raw_score"]))
                percentile_values.append(float(val["classroom performance"]))
                valid_terms.append(term)

    if len(term_labels) < 2:
        return {
            "next_term": "Prediction skipped (insufficient history)",
            "predicted_raw_score": None,
            "predicted_percentile": None,
            "model_used": None,
            "valid_terms": valid_terms,
        }

    # Encode terms as integers (implicitly ordered by label)
    le = LabelEncoder()
    term_indices = le.fit_transform(term_labels)
    next_term_idx = max(term_indices) + 1
    next_term_label = "Next Term"
    X = np.array(term_indices).reshape(-1, 1)

    def _select_model(name: str):
        if name == "linear":
            return LinearRegression()
        if name == "random_forest":
            return RandomForestRegressor(n_estimators=100, random_state=0)
        if name == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("XGBoost is not installed. Try: pip install xgboost")
            return XGBRegressor(n_estimators=100, random_state=0)
        if name == "quantile":
            return None
        raise ValueError(f"Unknown model_type '{name}'. Choose from 'linear', 'random_forest', 'xgboost', 'quantile'.")

    # Fit & predict
    if model_type == "quantile":
        try:
            import statsmodels.api as sm  # type: ignore
            X_q = sm.add_constant(X)
            raw_model = sm.QuantReg(np.asarray(raw_values), X_q).fit(q=quantile)
            pred_raw = float(raw_model.predict([1, next_term_idx])[0])
            pct_model = sm.QuantReg(np.asarray(percentile_values), X_q).fit(q=quantile)
            pred_pct = float(pct_model.predict([1, next_term_idx])[0])
            model_used = f"quantile(q={quantile})"
        except Exception:
            # Safe fallback
            reg = LinearRegression().fit(X, raw_values)
            pred_raw = float(reg.predict([[next_term_idx]])[0])
            reg2 = LinearRegression().fit(X, percentile_values)
            pred_pct = float(reg2.predict([[next_term_idx]])[0])
            model_used = "linear(fallback)"
    else:
        raw_model = _select_model(model_type)
        raw_model.fit(X, raw_values)
        pred_raw = float(raw_model.predict([[next_term_idx]])[0])

        pct_model = _select_model(model_type)
        pct_model.fit(X, percentile_values)
        pred_pct = float(pct_model.predict([[next_term_idx]])[0])
        model_used = model_type

    # Clip to axes
    if raw_axis is not None:
        raw_axis = _safe_axis(raw_axis)
        pred_raw = float(np.clip(pred_raw, raw_axis["ymin"], raw_axis["ymax"]))
    if pct_axis is not None:
        pred_pct = max(1.0, min(100.0, pred_pct))

    return {
        "next_term": next_term_label,
        "predicted_raw_score": round(pred_raw, 1),
        "predicted_percentile": round(pred_pct, 1),
        "model_used": model_used,
        "valid_terms": valid_terms,
    }

# =========================
# Trend classification & text
# =========================

def _order_terms(term_dict: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Stable order for term dictionaries."""
    if not term_dict:
        return []
    def _term_key(k: str):
        s = str(k)
        if s.startswith("Year "):
            y = int(re.findall(r"\d+", s)[0])
            return (0, y, 0)
        if "Term" in s:
            nums = re.findall(r"\d+", s)
            y = int(nums[0]); t = int(nums[1])
            return (1, y, t)
        if s in {"Static", "Most Recent"}:
            return (2, 9999, 9)
        nums = re.findall(r"\d+", s)
        y = int(nums[0]) if nums else 9999
        return (3, y, 9)
    keys_sorted = sorted(term_dict.keys(), key=_term_key)
    return [(k, term_dict[k]) for k in keys_sorted]

def _classify_trend(topx_dict: Dict[str, float], *, smaller_is_better: bool = True) -> Tuple[str, Dict[str, Any]]:
    """
    Classify trend on Top-x series (smaller = better).
    Returns (trend_type, extra) where extra may include {'from_term','to_term','direction'} for sudden changes.
    """
    items = _order_terms(topx_dict)
    n = len(items)
    if n == 0:
        return "stable_static", {}
    if n == 1:
        return "stable_static", {"p": float(list(topx_dict.values())[0])}

    vals = np.array([float(v) for _, v in items], dtype=float)
    deltas = np.diff(vals)
    max_jump_idx = int(np.argmax(np.abs(deltas)))
    max_jump = float(np.max(np.abs(deltas)))

    # Sudden window
    if max_jump >= 15.0:
        sudden_delta = float(deltas[max_jump_idx])
        direction = "positive" if sudden_delta < 0 else "negative"  # Top-x: down=better
        return f"sudden_{direction}", {
            "from_term": str(items[max_jump_idx][0]),
            "to_term": str(items[max_jump_idx + 1][0]),
            "direction": direction,
            "delta": sudden_delta,
        }

    total_change = float(vals[-1] - vals[0])  # Top-x: + = worse, − = better
    pos_backs = int(np.sum(deltas < -5.0))    # decreases (better)
    neg_backs = int(np.sum(deltas > 5.0))     # increases (worse)

    if total_change <= -7.0 and neg_backs <= 1:
        return "increasing", {}
    if total_change >= 7.0 and pos_backs <= 1:
        return "decreasing", {}
    if float(np.std(vals)) >= 8.0:
        return "fluctuating", {}

    mean_topx = float(np.mean(vals))
    if mean_topx <= 30.0:
        return "stable_positive", {}
    return "stable_negative", {}

# =========================
# Causal reasoning (graph-based)
# =========================

def _normalize_parents(parents: Any, feature_to_subject: Dict[str, str]) -> List[str]:
    """
    Normalize 'parents' (from generate_rich_reasoning) to a list of subject names
    using feature_to_subject mapping when possible.
    """
    if parents is None:
        seq: List[str] = []
    elif isinstance(parents, (list, tuple)):
        seq = list(map(str, parents))
    else:
        seq = [str(parents)]
    return [feature_to_subject.get(p, p) for p in seq]

def _pick_parent_explanations(
    subj_ordered: List[Tuple[str, float]],
    parent_pct_map: Dict[str, Dict[str, Any]],
    *,
    dataset: str,
    grade: str,
    parent_edges: Dict[str, Iterable[str]],
    max_parents: int = 1,
) -> Optional[List[Dict[str, Any]]]:
    """
    Use DOT (from->to) edges + CSV weights:
      - Remove self loops by subject key
      - Only keep edges present in CSV
      - Pick the single largest |coeff| as top explanation
    """
    coeff_file = locate_coeff(dataset, grade)
    df = pd.read_csv(coeff_file, dtype={"from": str, "to": str}).rename(columns=lambda c: str(c).strip().lower())
    required = {"from", "to", "weight"}
    if not required.issubset(df.columns):
        raise ValueError(f"Coeff CSV missing columns {required - set(df.columns)} in {coeff_file}")
    if df.empty:
        raise ValueError(f"Coeff CSV is empty: {coeff_file}")

    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    coeff_map = {(fr, to): w for fr, to, w in zip(df["from"], df["to"], df["weight"]) if pd.notna(w)}

    def _iter_to_feats(v: Iterable[str] | str) -> List[str]:
        if isinstance(v, (set, list, tuple)):
            out: List[str] = []
            stack = list(v)
            while stack:
                item = stack.pop()
                if isinstance(item, (set, list, tuple)):
                    stack.extend(item)
                else:
                    out.append(str(item))
            return out
        return [str(v)]

    best: Optional[Tuple[str, str, float]] = None
    tried_nonself = 0
    tried_examples: List[str] = []

    for raw_from, raw_tos in parent_edges.items():
        from_feat = str(raw_from)
        fk = _subject_key(from_feat)
        for to_feat in _iter_to_feats(raw_tos):
            tk = _subject_key(to_feat)
            if tk == fk:
                continue
            tried_nonself += 1
            key = (from_feat, str(to_feat))
            if key not in coeff_map:
                if len(tried_examples) < 8:
                    tried_examples.append(f"({from_feat} -> {to_feat})")
                continue
            w = float(coeff_map[key])
            if (best is None) or (abs(w) > abs(best[2])):
                best = (from_feat, str(to_feat), w)

    if best is None:
        if tried_nonself == 0:
            return None
        raise ValueError(
            "No non-self edges matched in coeff CSV. "
            f"Tried examples: {', '.join(tried_examples) or '<none>'}. CSV={coeff_file}"
        )

    from_feat, _to_feat, coeff = best

    def _latest_and_recent(series_dict: Dict[str, float]) -> Tuple[Optional[float], Optional[float]]:
        ordered = _order_terms(series_dict)
        latest = float(ordered[-1][1]) if ordered else None
        p_recent = float(ordered[-1][1]) - float(ordered[-2][1]) if len(ordered) >= 2 else None
        return latest, p_recent

    payload = (parent_pct_map or {}).get(from_feat, {})
    series = payload.get("values", {}) if isinstance(payload, dict) else {}
    latest, p_recent = _latest_and_recent(series) if isinstance(series, dict) and series else (None, None)

    return [{
        "name": from_feat,
        "abs_corr": abs(coeff),
        "coeff": coeff,
        "p_recent": p_recent,
        "latest": latest,
    }]

def generate_rich_reasoning(
    dataset: str,
    grade: str,
    data: pd.DataFrame,
    student_id: str,
    subject: str,
    dot_path: str,
    column_summary_path: str,
) -> Tuple[List[str], List[str]]:
    """
    Generate user-friendly interpretation focusing on clear trends and understandable causal factors.
    Returns:
        (lines, selected_parents)
    """
    from module2_personalized_suggestion.m2_utils.utils_main import find_parent  # lazy import

    # Subject performance
    subject_topx = get_termwise_percentiles(data, student_id, subject, column_summary_path)
    if not subject_topx:
        subject_topx = get_yearly_or_static_percentiles(data, student_id, subject, column_summary_path)
    subj_ordered = _order_terms(subject_topx or {})

    # Health subjects: lightweight messaging
    if subject in HEALTH_SUBJECTS:
        return [
            "<b>Note</b>: The available health-related data are limited at this stage; more information is needed for deeper insights."
        ], []

    # Trend headline
    trend_type, extra = _classify_trend(subject_topx or {}, smaller_is_better=True)
    trend_map = {
        "stable_static": f"<b>Status</b>: Limited value is available for {_i(subject)}. More data are needed for trend analysis.",
        "increasing": f"<b>Trend</b>: Continuous improvement in {_i(subject)} across terms—an excellent trajectory!",
        "decreasing": f"<b>Trend</b>: Declining performance in {_i(subject)} across terms—attention needed.",
        "fluctuating": f"<b>Trend</b>: Fluctuating performance in {_i(subject)} across terms—showing potential but requiring attention.",
        "stable_positive": f"<b>Trend</b>: Stable and strong performance in {_i(subject)}—keep up the trajectory!",
        "stable_negative": f"<b>Trend</b>: Stable performance in {_i(subject)} over time—additional excitement may help.",
        "sudden_positive": f"<b>Trend</b>: Sudden improvement in {_i(subject)} from {extra.get('from_term','an earlier period')} to {extra.get('to_term','a later period')}—an encouraging breakthrough!",
        "sudden_negative": f"<b>Trend</b>: Sudden decline in {_i(subject)} from {extra.get('from_term','an earlier period')} to {extra.get('to_term','a later period')}—requires investigation.",
    }
    headline = trend_map.get(trend_type, f"<b>Trend</b>: {_i(subject)} shows mixed performance patterns.")

    # Parent graph mining
    df_map = pd.read_csv(column_summary_path)
    feat_series = df_map["Feature_in_Dot"].astype(str)
    df_subj = df_map[df_map["Subject"] == subject]

    def _explode(series: pd.Series) -> List[str]:
        return _explode_feature_list(series)

    mapped_cols = _explode(df_subj.get("Feature_in_Dot", pd.Series(dtype=str)))
    nodes = mapped_cols or [subject]

    parent_feats: set[str] = set()
    for node in nodes:
        for p in find_parent(dot_path, str(node)):
            p = str(p).strip()
            if p:
                parent_feats.add(p)

    # parent_edges: from_feat -> {to_feat1, ...}
    parent_edges: Dict[str, set[str]] = defaultdict(set)
    for to in nodes:
        for p in find_parent(dot_path, str(to)):
            p = str(p).strip()
            if p:
                parent_edges[p].add(str(to))

    # Parent subjects (map feature -> subject when possible)
    parent_subjects: set[str] = set()
    for feat in parent_feats:
        m = df_map[feat_series.str.contains(fr"\b{re.escape(feat)}\b", regex=True, na=False)]
        if not m.empty:
            parent_subjects.update(m["Subject"].astype(str).tolist())
        else:
            parent_subjects.add(feat)
    parent_subjects.discard(subject)
    if any(p.startswith("Science (") for p in parent_subjects):
        parent_subjects.discard("Science")
    parents = sorted(x for x in parent_subjects if x and x.lower() != "nan")

    # Percentiles for parents
    parent_pct_map = get_parents_termwise_percentiles(data, student_id, parents, column_summary_path)
    top_infos = _pick_parent_explanations(
        subj_ordered,
        parent_pct_map,
        parent_edges=parent_edges,
        dataset=dataset,
        grade=grade,
    )

    # Causal lines
    causal_lines: List[str] = []
    if not top_infos:
        if trend_type == "stable_static":
            return [headline], parents
        causal_lines.append(
            "At this stage, no direct causes have been identified from the available data. As more information becomes available, we can provide clearer insights."
        )
    else:
        info = top_infos[0]
        parent_name = info["name"]
        feature_to_subject = dict(zip(df_map["Feature_in_Dot"].astype(str), df_map["Subject"].astype(str)))
        parent_name = feature_to_subject.get(parent_name, parent_name)

        reason_by_trend = {
            "decreasing": f"The downward pattern in {_i(subject)} indicates that the student's interest in this subject may need to be improved.",
            "increasing": f"The improvement in {_i(subject)} suggests your student is increasingly engaged—consistent effort and growing confidence are turning into steady gains.",
            "fluctuating": f"The student's interest in this area varies a lot. The fluctuation in {_i(subject)} is most likely influenced by changes in {_i(parent_name)}.",
            "sudden_positive": f"The sudden progress in {_i(subject)} may be related to the influence of {_i(parent_name)} at this stage.",
            "sudden_negative": f"A possible reason for the sudden drop in {_i(subject)} could be the influence of {_i(parent_name)}.",
            "stable_positive": f"The student's continuous practice and sustained motivation have kept {_i(subject)} results excellent and stable over time.",
        }
        text = reason_by_trend.get(trend_type, f"The performance in {_i(subject)} may be influenced by {_i(parent_name)}.")
        causal_lines.append("<b>Possible reason:</b>")
        causal_lines.append(text)

    lines = [headline] + causal_lines if causal_lines else [headline]
    selected_parents = [info["name"] for info in (top_infos or [])]
    return lines, selected_parents

# =========================
# Benchmarks & potentials
# =========================

def pick_internal_benchmark(subject: str, cycle: str) -> str:
    """Pick appropriate benchmark type based on subject and cycle."""
    subject_l = str(subject).lower()
    cycle_l = str(cycle).lower()

    if any(k in subject_l for k in ["cat4", "ngrt", "pte", "ptm", "pts", "pass"]):
        return "gl_sas"
    if "abt" in subject_l:
        return "abt_g1_8"
    if "kg" in cycle_l or "cycle1" in cycle_l:
        return "internal_cycle1"
    if "cycle2" in cycle_l:
        return "internal_cycle2"
    if "cycle3" in cycle_l:
        return "internal_cycle3"
    return "internal_cycle1"

def _is_pct_benchmark(benchmark_type: str) -> Optional[str]:
    """Map benchmark types to percent-form keys when applicable."""
    t = (benchmark_type or "").lower()
    if t.startswith("abt"):
        return "abt_pct"
    if t.startswith("gl"):
        return "gl_pct"
    return None

def get_school_benchmark(score: float, benchmark_type: str, *, percentile: Optional[float] = None) -> str:
    """
    Describe school benchmark band for a given score or percentile (for GL/ABT).
    """
    pct_key = _is_pct_benchmark(benchmark_type)
    if pct_key is not None:
        val = percentile if percentile is not None else score
        if val is None:
            return "Not Available"
        try:
            val = float(val)
        except Exception:
            return "Not Available"
        val = max(0.0, min(100.0, val))
        rules = PCT_BENCHMARKS[pct_key]
    else:
        if score is None:
            return "Not Available"
        try:
            val = float(score)
        except Exception:
            return "Not Available"
        rules = BENCHMARKS.get(benchmark_type, [])

    for rule in rules:
        low, high = rule["range"]
        if low <= val <= high:
            return rule["desc"]
    return "Not Available"

def get_best_potential(score: float, benchmark_type: str) -> float:
    """Compute an optimistic-but-realistic next-step target (before axis clamping)."""
    if benchmark_type.startswith("internal") or benchmark_type.startswith("abt"):
        return round(max(score * 1.03, 70.0), 1)
    if benchmark_type == "gl_sas":
        return max(score + 3, 97)
    if benchmark_type == "gl_stanine":
        return max(score + 1, 5)
    return score

# =========================
# Output helpers (shared)
# =========================

def safe_get_case_insensitive(df_row: pd.DataFrame, col: str, default: str = "") -> str:
    cols_map = {c.lower(): c for c in df_row.columns}
    key = col.lower()
    if key in cols_map:
        val = df_row[cols_map[key]].values[0]
        return "" if pd.isna(val) else str(val)
    return default

def build_student_meta(
    observed_data: pd.DataFrame,
    *,
    student_id: str,
    dataset: str,
    iteration: str,
    cycle: str,
    latest_grade: str,
) -> Dict[str, Any]:
    """Uniform student meta header shared by modules."""
    return {
        "student_id": student_id,
        "dataset": dataset,
        "iteration": iteration,
        "name": safe_get_case_insensitive(observed_data, "Name"),
        "surname": safe_get_case_insensitive(observed_data, "Surname"),
        "dob": safe_get_case_insensitive(observed_data, "DOB"),
        "cycle": cycle,
        "grade": latest_grade,
    }

def make_output_skeleton(
    student_meta: Dict[str, Any],
    key_insights: Dict[str, Any],
    *,
    results: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Produce standard header: {**student_meta, "key_insights": key_insights, "results": {}}
    - results: optionally pass partial results (default empty dict)
    - extra_meta: extra info (e.g., generated_at, model configs) merged to top-level
    """
    base = dict(student_meta)
    if extra_meta:
        base.update(extra_meta)
    base["key_insights"] = key_insights
    base["results"] = results if results is not None else {}
    return base

def save_output(output: Dict[str, Any], out_dir: Path, filename: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)
    return path

# =========================
# Radar / key insights
# =========================

def load_colmap(colmap_path: str = COLMAP_PATH) -> pd.DataFrame:
    """Load and sanitize the column mapping sheet."""
    df = pd.read_csv(colmap_path)
    df = df.copy()
    df["_cat_norm"] = df["Category"].astype(str).map(_norm_cat)
    df["SetMin"] = pd.to_numeric(df.get("SetMin", 0), errors="coerce").fillna(0.0)
    df["SetMax"] = pd.to_numeric(df.get("SetMax", 100), errors="coerce").fillna(100.0)
    df["Feature_in_Dot"] = df["Feature_in_Dot"].astype(str)
    return df

def compute_radar_scores(
    observed_data: pd.DataFrame,
    colmap_df: pd.DataFrame,
    categories: List[str] = CATEGORIES,
) -> Tuple[Dict[str, Optional[int]], Dict[str, List[float]]]:
    """
    Compute per-category 0–100 radar scores and keep raw values for traceability.
    Health: only BMI/WHO_Zscore/Vision_Level contribute to normalized score.
    """
    radar_scores: Dict[str, Optional[int]] = {}
    raw_values: Dict[str, List[float]] = {}

    for cat in categories:
        cnorm = _norm_cat(cat)
        rows = colmap_df[colmap_df["_cat_norm"] == cnorm]

        vals: List[float] = []
        norm_vals: List[float] = []

        for _, r in rows.iterrows():
            col = r["Feature_in_Dot"]

            # Health special: only a subset contributes to score
            if cat == "Health" and col not in {"BMI", "WHO_Zscore", "Vision_Level"}:
                if col in observed_data.columns:
                    v = pd.to_numeric(observed_data[col].values[0], errors="coerce")
                    if pd.notna(v):
                        vals.append(float(v))
                continue

            if col in observed_data.columns and col not in {"DOB", "Name", "Surname"}:
                v = pd.to_numeric(observed_data[col].values[0], errors="coerce")
                if pd.notna(v):
                    v = float(v)
                    vals.append(v)

                    mn, mx = float(r["SetMin"]), float(r["SetMax"])
                    nv = (v - mn) / (mx - mn) * 100.0 if mx > mn else np.nan
                    if np.isfinite(nv):
                        norm_vals.append(float(np.clip(nv, 0, 100)))

        raw_values[cat] = vals
        if norm_vals:
            mean_val = float(np.mean(norm_vals))
            max_val = float(np.max(norm_vals))
            score = 0.7 * mean_val + 0.3 * max_val
            radar_scores[cat] = int(round(score))
        else:
            radar_scores[cat] = None

    return radar_scores, raw_values

def build_key_insights(radar_scores: Dict[str, Optional[int]]) -> Dict[str, Any]:
    """Compose the key_insights block for UI/downstream modules."""
    return {
        "radar_chart": radar_scores,
        "description": [
            "Academics: Captures analytical ability and learning performance",
            "S, E & Wellbeing: Captures interpersonal skills and emotional resilience",
            "Health: Captures physical wellbeing and daily consistency",
        ],
    }

# =========================
# Recommendations
# =========================

def _filter_actionable_parents(parent_list: List[str]) -> List[str]:
    """Filter out immutable or health-only factors (policy-level)."""
    from modules.module4_actual_performance.m4_config.config_kbza import (  # type: ignore
        IMMUTABLE_INSIGHTS,
    )
    actionable: List[str] = []
    for parent in parent_list:
        name = str(parent).lower().strip()
        is_immutable = any(k.lower() in name for k in IMMUTABLE_INSIGHTS.keys())
        is_health_indicator = any(h.lower() in name for h in HEALTH_SUBJECTS)
        if not is_immutable and not is_health_indicator:
            actionable.append(parent)
    return actionable

def _extract_subject_pct_from_block(percentile_rankings_dict: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Extract {term: Top-x} from the subject percentile block."""
    if not percentile_rankings_dict:
        return {}
    out: Dict[str, float] = {}
    for term, info in percentile_rankings_dict.items():
        v = info.get("classroom performance")
        if v is not None:
            out[term] = float(v)
    return out

def generate_suggestions_from_parents(
    subject: str,
    parent_pct_map: Dict[str, Dict[str, Any]],
    *,
    subject_last_percentile: Optional[float],
    subject_termwise_percentiles: Optional[Dict[str, float]] = None,
    threshold: float = 80,
) -> List[str]:
    """
    Generate actionable recommendations based on trend analysis and related factors.
    """
    recs: List[str] = []
    if subject in HEALTH_SUBJECTS:
        recs.append("For any health concerns, please consult qualified healthcare professionals for guidance.")

    if parent_pct_map:
        parent_pct_map = {p: payload for p, payload in parent_pct_map.items() if _filter_actionable_parents([p])}

    subject_termwise_percentiles = subject_termwise_percentiles or {}
    trend_type, extra = _classify_trend(subject_termwise_percentiles, smaller_is_better=True) if subject_termwise_percentiles else ("stable_static", {})

    parent_names = list((parent_pct_map or {}).keys())
    parents_str = ", ".join(f"<i>{p}</i>" for p in parent_names[:2]) if parent_names else ""

    if trend_type == "decreasing":
        recs.append("Set a concrete and clear goal for the week and keep an eye on classroom performance over the term.")
    elif trend_type == "increasing":
        recs.append("This student is doing well with the current routine. A quick check each week can help identify and celebrate their progress.")
    elif trend_type == "fluctuating":
        recs.append("Choose a regular study time each day. Focus on small, manageable tasks to help your student make steady progress.")
        if parents_str:
            recs.append(f"Spend some time strengthening {parents_str}. Then introduce new topics gradually to build confidence and steady progress.")
    elif trend_type == "sudden_positive":
        ft = extra.get("from_term", "a prior term"); tt = extra.get("to_term", "the next term")
        recs.append(f"Celebrate the breakthrough from {ft} to {tt}! Please keep up the trajectory that led to this improvement.")
        if parents_str:
            recs.append(f"{parents_str} is showing a positive effect, and building on this area may support further growth.")
    elif trend_type == "sudden_negative":
        ft = extra.get("from_term", "a prior term"); tt = extra.get("to_term", "the next term")
        recs.append(f"Look into changes from {ft} to {tt}, like assessments, timetable, and class participation. This can help your student adjust smoothly.")
        if parents_str:
            recs.append(f"Spend 2-3 weeks focusing on {parents_str}. Two short check-ins each week can help your student regain steady progress.")
    elif trend_type == "sudden":
        ft = extra.get("from_term", "a prior term"); tt = extra.get("to_term", "the next term")
        recs.append(f"Take a moment to look over changes from {ft} to {tt}, like assessments, timetable, and class participation. This can help your student adjust smoothly.")
        if parents_str:
            recs.append(f"Spend 2-3 weeks focusing on {parents_str}. Two short check-ins each week can help your child make steady progress.")
    elif trend_type == "stable_positive":
        recs.append("Your student is doing well with their current routine. Adding a few different activities can make learning even more enjoyable.")
    elif trend_type == "stable_negative":
        if parents_str:
            recs.append(f"Spending some time (say, 10 minutes) each day on {parents_str} can help your student build confidence over time.")
        else:
            recs.append("Regular short practice in day-to-day learning can gradually build your student's confidence.")
        recs.append("Set small weekly goals and celebrate the progress your student makes.")
    else:  # stable_static / unknown
        if subject not in HEALTH_SUBJECTS:
            recs.append("Start with short daily practice and a small weekly goal to help your student settle into a comfortable routine.")
            recs.append("Collect more term-by-term information to better support your student and celebrate their progress.")

    return recs


# =======================================
# Section 3: Subject-level pipeline
# =======================================
def lookup_raw_axis(colmap_df: pd.DataFrame, subject: str, relaxed_match: bool = False) -> dict:
    """
    Look up raw-score y-axis bounds (ymin, ymax) for a given subject from column_mappings.csv.
    """
    required_cols = {"Subject", "ymin", "ymax"}
    missing = required_cols - set(colmap_df.columns)
    if missing:
        raise KeyError(f"column_mappings is missing required columns: {sorted(missing)}")

    if relaxed_match:
        subj_series = colmap_df["Subject"].astype(str).str.strip().str.lower()
        target = str(subject).strip().lower()
        row = colmap_df.loc[subj_series == target]
    else:
        row = colmap_df.loc[colmap_df["Subject"] == subject]

    if row.empty:
        raise KeyError(f"Subject not found in column_mappings: {subject}")

    try:
        ymin = float(row.iloc[0]["ymin"])
        ymax = float(row.iloc[0]["ymax"])
    except Exception as e:
        raise ValueError(f"Invalid ymin/ymax values for subject '{subject}': {e}")

    return {"ymin": ymin, "ymax": ymax}


def build_subject_block(
    subject: str,
    student_id: str,
    latest_grade: str,
    cycle: str,
    causal_df: pd.DataFrame,
    all_df: pd.DataFrame,
    colmap_df: pd.DataFrame,
    dot_path: str,
    pred_model: str,
    pred_quantile: float,
) -> Dict[str, Any]:
    """
    Produce the full block for one subject:
    - percentile_rankings (+ school benchmark + best potential)
    - plot_axes
    - next_term_prediction
    - Interpretation
    - Recommendation
    - errors
    """
    block: Dict[str, Any] = {
        "percentile_rankings": {},
        "next_term_prediction": {},
        "plot_axes": {},
        "Interpretation": [],
        "Recommendation": [],
        "errors": {},
    }

    # Axes (and clamp guard)
    try:
        raw_axis = lookup_raw_axis(colmap_df, subject)
    except Exception as e:
        raw_axis = {"ymin": 0.0, "ymax": 100.0}
        block["errors"]["plot_axes"] = f"{type(e).__name__}: {e}"
    raw_axis = _safe_axis(raw_axis)
    block["plot_axes"] = {"raw_score": raw_axis, "percentile": {"ymin": 0.0, "ymax": 100.0}}

    # Percentiles
    try:
        termwise_info = get_percentile_rankings(
            all_df, student_id, subject, column_summary_path=COLMAP_PATH
        )
        enhanced: Dict[str, Any] = {}
        for term, vals in (termwise_info or {}).items():
            raw_score = _to_float_or_none(vals.get("raw_score"))
            rank_pct = _to_float_or_none(vals.get("percentile"))
            if raw_score is None or rank_pct is None:
                continue
            rank_pct = float(np.clip(rank_pct, 0.0, 100.0))

            benchmark_type = pick_internal_benchmark(subject, cycle)
            best_pot = get_best_potential(raw_score, benchmark_type)
            best_pot = min(max(best_pot, raw_axis["ymin"]), raw_axis["ymax"])

            enhanced[term] = {
                "raw_score": round(raw_score, 1),
                "classroom performance": rank_pct,
                "school benchmark": get_school_benchmark(
                    raw_score, benchmark_type, percentile=_invert_percentile(rank_pct)
                ),
                "best potential": best_pot,
            }
        block["percentile_rankings"] = enhanced
    except Exception as e:
        block["errors"]["percentile_rankings"] = f"{type(e).__name__}: {e}"

    # Prediction
    try:
        if block["percentile_rankings"]:
            pred = predict_next_term_score(
                block["percentile_rankings"],
                model_type=pred_model,
                raw_axis=block["plot_axes"]["raw_score"],
                pct_axis=block["plot_axes"]["percentile"],
                quantile=pred_quantile,
            )
        else:
            pred = {}
        block["next_term_prediction"] = pred
    except Exception as e:
        block["errors"]["next_term_prediction"] = f"{type(e).__name__}: {e}"

    # Interpretation
    parents: Any = None
    try:
        explanation, parents = generate_rich_reasoning(
            dataset="kbza",  # or from args.dataset if needed
            grade=latest_grade,
            data=causal_df,
            student_id=student_id,
            subject=subject,
            dot_path=dot_path,
            column_summary_path=COLMAP_PATH,
        )
        block["Interpretation"] = explanation  # already one-sentence-per-line
    except Exception as e:
        block["errors"]["Interpretation"] = f"{type(e).__name__}: {e}"

    # Recommendation
    try:
        df_map = pd.read_csv(COLMAP_PATH)
        feature_to_subject = dict(zip(df_map["Feature_in_Dot"].astype(str), df_map["Subject"].astype(str)))
        parents_subject = _normalize_parents(parents, feature_to_subject)

        parent_pct_map = get_parents_termwise_percentiles(
            causal_df, student_id, parents_subject, column_summary_path=COLMAP_PATH
        )

        subject_last_percentile = None
        if block["percentile_rankings"]:
            sorted_terms = _sort_terms(list(block["percentile_rankings"].keys()))
            if sorted_terms:
                last_term = sorted_terms[-1]
                subject_last_percentile = block["percentile_rankings"][last_term].get("classroom performance")

        subject_termwise_percentiles = _extract_subject_pct_from_block(block["percentile_rankings"])
        suggestions = generate_suggestions_from_parents(
            subject,
            parent_pct_map,
            subject_last_percentile=subject_last_percentile,
            subject_termwise_percentiles=subject_termwise_percentiles,
            threshold=80,
        )
        block["Recommendation"] = suggestions or []
    except Exception as e:
        block["errors"]["Recommendation"] = f"{type(e).__name__}: {e}"

    return block


def build_category_block(
    category: str,
    latest_grade: str,
    cycle: str,
    student_id: str,
    causal_df: pd.DataFrame,
    all_df: pd.DataFrame,
    colmap_df: pd.DataFrame,
    dot_path: str,
    pred_model: str,
    pred_quantile: float,
) -> Dict[str, Any]:
    """
    Build the per-category block:
      - available_subjects
      - subjects{subject_name -> subject_block}
    """
    block: Dict[str, Any] = {"available_subjects": [], "subjects": {}}
    try:
        subject_list = get_available_subjects(
            latest_grade, category, summary_path=FEATURE_SUMMARY_PATH
        )
        block["available_subjects"] = subject_list
    except Exception as e:
        block.update({"error": f"get_available_subjects failed: {type(e).__name__}: {e}"})
        return block

    for subject in block["available_subjects"]:
        block["subjects"][subject] = build_subject_block(
            subject=subject,
            student_id=student_id,
            latest_grade=latest_grade,
            cycle=cycle,
            causal_df=causal_df,
            all_df=all_df,
            colmap_df=colmap_df,
            dot_path=dot_path,
            pred_model=pred_model,
            pred_quantile=pred_quantile,
        )
    return block

# =======================================
# Section 4: Additional Information in metadata
# =======================================
def compute_age_years(observed_data: pd.DataFrame) -> int | None:
    """
    Compute student's age in full years from the DOB field in `observed_data`.

    The function:
      - Looks for the column named 'DOB' (case-insensitive).
      - Accepts common date formats (YYYY-MM-DD, DD/MM/YYYY, MM/DD/YYYY, etc.).
      - Falls back to pandas' smart parser if needed.
      - Returns None if DOB is missing or unparseable.

    Parameters
    ----------
    observed_data : pd.DataFrame
        One-row dataframe for the target student.

    Returns
    -------
    int | None
        Age in whole years, or None if not available.
    """
    if observed_data is None or observed_data.empty:
        return None

    cols_map = {c.lower(): c for c in observed_data.columns}
    dob_col = cols_map.get("dob")
    if not dob_col:
        return None

    raw = observed_data.iloc[0][dob_col]
    if pd.isna(raw):
        return None

    # Parse to date
    if isinstance(raw, pd.Timestamp):
        dob = raw.date()
    else:
        s = str(raw).strip()
        dob = None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y", "%d.%m.%Y"):
            try:
                dob = datetime.strptime(s, fmt).date()
                break
            except Exception:
                continue
        if dob is None:
            try:
                parsed = pd.to_datetime(s, errors="coerce")
                dob = parsed.date() if pd.notna(parsed) else None
            except Exception:
                dob = None

    if dob is None:
        return None

    today = date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    return int(age) if age >= 0 else None


def build_academic_intro(academics_block: dict) -> str | None:
    """
    Build a concise academic summary such as:
      'Overall 82% | Trend: +3% since last term'

    Definitions
    -----------
    - Overall: mean of (100 - TopX) across all subjects using the most recent term,
               rounded to nearest integer. (TopX is "smaller is better", so 100-TopX
               converts to an intuitive "higher is better" percentage.)
    - Trend: difference between the current mean (most recent term) and the previous
             mean (previous term), rounded to integer and signed (+/-). If previous
             data are missing, the summary degrades to 'Overall XX%'.

    Parameters
    ----------
    academics_block : dict
        The 'Academics' category block produced by your pipeline
        (containing 'subjects' -> {subject -> percentile_rankings ...}).

    Returns
    -------
    str | None
        Summary string or None if insufficient data.
    """
    if not academics_block or "subjects" not in academics_block:
        return None

    latest_scores: list[float] = []
    prev_scores: list[float] = []

    subjects = academics_block.get("subjects") or {}
    for _, subj_block in subjects.items():
        pr = subj_block.get("percentile_rankings") or {}
        if not pr:
            continue
        terms = sorted(pr.keys(), key=lambda t: t)
        if not terms:
            continue

        # Most recent
        last = terms[-1]
        last_topx = pr[last].get("classroom performance")
        if last_topx is not None:
            latest_scores.append(100.0 - float(last_topx))

        # Previous (if any)
        if len(terms) >= 2:
            prev = terms[-2]
            prev_topx = pr[prev].get("classroom performance")
            if prev_topx is not None:
                prev_scores.append(100.0 - float(prev_topx))

    if not latest_scores:
        return None

    overall = int(round(float(np.mean(latest_scores))))
    if prev_scores:
        trend = float(np.mean(latest_scores)) - float(np.mean(prev_scores))
        sign = "+" if trend >= 0 else ""
        return f"Overall {overall}% | Trend: {sign}{int(round(trend))}% since last term"
    return f"Overall {overall}%"


def build_strengths_and_interests_intro(results_block: dict, top_k: int = 3) -> str | None:
    """
    Build a short strengths & interests summary by selecting subjects with the best
    current standing (smallest TopX percentile in the most recent term) 
    within the 'Academics' category only.

    Example output
    --------------
    'Science, Reading, Problem-Solving'

    Parameters
    ----------
    results_block : dict
        The entire 'results' dictionary from your output skeleton.
    top_k : int, default=3
        Number of subjects to list.

    Returns
    -------
    str | None
        Comma-separated subject names or None if insufficient data.
    """
    if not results_block:
        return None

    # Focus only on the 'Academics' category
    academics_block = results_block.get("Academics")
    if not academics_block or "subjects" not in academics_block:
        return None

    subjects = academics_block.get("subjects") or {}
    candidates: list[tuple[float, str]] = []  # (TopX, subject_name)

    for subj_name, subj_block in subjects.items():
        pr = subj_block.get("percentile_rankings") or {}
        if not pr:
            continue
        terms = sorted(pr.keys(), key=lambda t: t)
        if not terms:
            continue
        last = terms[-1]
        last_topx = pr[last].get("classroom performance")
        if last_topx is not None:
            candidates.append((float(last_topx), str(subj_name)))

    if not candidates:
        return None

    # Smaller TopX = better standing
    candidates.sort(key=lambda x: x[0])
    names = [name for _, name in candidates[:max(1, top_k)]]
    return ", ".join(names)
