#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: my_child_performance_enhanced.py
@time: 10/14/2025
@desc:
Actual Performance (Header Only) — Enhanced JSON Outputs

This script keeps the "header-only" runtime (no heavy per-subject pipelines),
but adds several compact analytics written into the final JSON:

1) discipline_time_series
   - For each academic subject, list time-stamped raw scores for the student
     and the % change from the previous timestamp to the latest one.

2) engagement
   - attendance_rate & punctuality_rate (if available in data),
   - 3-bin engagement classification of subjects based on latest Top-X percentile
     (smaller is better), and an overall "engagement_indicator" %.

3) health
   - Sleep, Physical Activity, Screen Time: latest usage/time, rating
     (Excellent/Good/Monitor) by common standards, and short recommendations
     split into "continue" and "increase".

4) comparative_benchmarks
   - For each academic subject: current raw score, current Top-X percentile
     (if available), % change vs previous timestamp, and class average
     (Grade+Class grouping if possible, else by Grade only).

Outputs are appended to the header JSON and saved to
  ./result/{dataset}/my_child_performance/my_child_performance_{student_id}.json

Notes:
- The script reuses existing utilities but avoids building per-subject heavy
  blocks to keep this lightweight.
- It is resilient to missing columns; unavailable items are omitted or marked.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, date
import argparse
import sys
import json
import re
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module1_causal_graph.m1_utils.utils_main import prepare_paths, grade_to_cycle
from module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from module4_actual_performance.m4_utils.utils_main import (
    CATEGORIES,
    COLMAP_PATH,
    load_kbza_trend,
    build_student_meta,
    make_output_skeleton,
    save_output,
    load_colmap,
    compute_radar_scores,
    build_key_insights,
    compute_age_years,
    build_category_block,
    build_academic_intro,
    build_strengths_and_interests_intro,
    get_available_subjects,
    FEATURE_SUMMARY_PATH,
)

# -----------------------------
# Helpers (local, lightweight)
# -----------------------------
NUMYEAR_ANY = re.compile(r"_(\d{4})(?=(_|$))", re.IGNORECASE)   # _2324/_2425/_2025
TERM_ANY = re.compile(r"_(?:term)\s*\d+(?=(_|$))", re.IGNORECASE)


def _explode_feature_list(series: pd.Series) -> List[str]:
    parts: List[str] = []
    for s in series.dropna().astype(str).tolist():
        parts.extend(re.split(r"[,\|;、，/]+", s))
    return [c.strip() for c in parts if c.strip()]


def _subject_key(name: str) -> str:
    s = str(name).strip()
    s = s.replace("-", " ").replace("/", " ")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = NUMYEAR_ANY.sub("", s)
    s = TERM_ANY.sub("", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def _extract_time_label(colname: str) -> str:
    for suffix in ["_Term1", "_Term2", "_Term3"]:
        if colname.endswith(suffix):
            return colname.split("_")[-2] + "-" + suffix.replace("_", " ")  # e.g., 2324 Term 1
    m = re.search(r"_(\d{4})$", colname)
    if m:
        return f"Year {m.group(1)}"
    return "Most Recent"


def _percent_change(prev: float, cur: float) -> Optional[float]:
    try:
        if prev is None or cur is None:
            return None
        if prev == 0:
            return None
        return round((cur - prev) / abs(prev) * 100.0, 1)
    except Exception:
        return None


def _to_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


# -------------------------------------------
# 1) Discipline time series (raw scores + d%)
# -------------------------------------------

def build_discipline_time_series(
    all_df: pd.DataFrame,
    student_id: str,
    colmap_df: pd.DataFrame,
    latest_grade: str,
    summary_path: str,
) -> Dict[str, Any]:
    """先按 *实际 Academics 学科*（来自 feature_summary.xlsx）筛课，再输出时间序列与最近一次百分比变化。"""
    out: Dict[str, Any] = {}
    try:
        subjects = get_available_subjects(latest_grade, "Academics", summary_path)
    except Exception:
        subjects = colmap_df[colmap_df["Category"].astype(str).str.strip().str.lower() == "academics"][
            "Subject"
        ].dropna().astype(str).unique().tolist()

    def _year_term_key(col: str) -> tuple:
        s = col.lower()
        digits = ''.join(ch for ch in s if ch.isdigit())
        y = int(digits[-4:]) if len(digits) >= 4 else 9999
        idx = s.find('term')
        t = 9
        if idx != -1:
            term_digits = ''.join(ch for ch in s[idx:] if ch.isdigit())
            if term_digits:
                try:
                    t = int(term_digits)
                except Exception:
                    t = 9
        return (y, t, col)

    sid = str(student_id)
    ids = all_df["Student_ID"].astype(str)
    if sid not in set(ids):
        return out
    srow = all_df.loc[ids == sid]

    for subj in subjects:
        rows = colmap_df[colmap_df["Subject"] == subj]
        feat_cols = _explode_feature_list(rows.get("Feature_in_Dot", pd.Series(dtype=str)))
        feat_cols = [c for c in feat_cols if c in all_df.columns]
        time_cols = [c for c in feat_cols if (any(ch.isdigit() for ch in c) or ('term' in c.lower()))]
        if not time_cols:
            out[subj] = {"series": [], "pct_change_latest": None, "status": "insufficient_data"}
            continue

        time_cols = sorted(set(time_cols), key=_year_term_key)
        series: List[Dict[str, Any]] = []
        for c in time_cols:
            v = _to_float(srow.iloc[0][c]) if c in srow.columns else None
            if v is None:
                continue
            series.append({"time": _extract_time_label(c), "raw_score": round(v, 2)})

        if len(series) == 0:
            out[subj] = {"series": [], "pct_change_latest": None, "status": "insufficient_data"}
            continue

        pct_change = None
        if len(series) >= 2:
            prev = _to_float(series[-2]["raw_score"])
            cur = _to_float(series[-1]["raw_score"])
            pct_change = _percent_change(prev, cur)

        out[subj] = {"series": series, "pct_change_latest": pct_change, "status": "ok"}

    return out


# -------------------------------------------------------
# 2) Engagement: attendance/punctuality + 3-bin & overall
# -------------------------------------------------------

def _find_numeric(observed: pd.DataFrame, *keys: str) -> Optional[float]:
    cols = [c for c in observed.columns]
    lowmap = {c.lower(): c for c in cols}
    for k in keys:
        k = k.lower()
        # direct key
        if k in lowmap:
            v = _to_float(observed.iloc[0][lowmap[k]])
            if v is not None:
                return v
        # fuzzy contains
        for lc, orig in lowmap.items():
            if k in lc:
                v = _to_float(observed.iloc[0][orig])
                if v is not None:
                    return v
    return None


def _latest_topx_for_subject(
    all_df: pd.DataFrame, student_id: str, subject: str, colmap_df: pd.DataFrame
) -> Optional[float]:
    """Compute latest Top-X percentile (smaller=better) based on subject's mapped columns.
    If no percentile context, fall back to ranking within cohort for the latest raw column.
    """
    # columns for this subject
    rows = colmap_df[colmap_df["Subject"] == subject]
    feat_cols = _explode_feature_list(rows.get("Feature_in_Dot", pd.Series(dtype=str)))
    feat_cols = [c for c in feat_cols if c in all_df.columns]
    if not feat_cols:
        return None

    # pick most recent time column (prefer Term/Year)
    def _key(col: str):
        m = re.findall(r"(\d{4})", col)
        y = int(m[-1]) if m else 9999
        mt = re.search(r"term\s*(\d+)", col, re.I)
        t = int(mt.group(1)) if mt else 9
        return (y, t, col)

    time_cols = sorted([c for c in feat_cols if NUMYEAR_ANY.search(c) or TERM_ANY.search(c)], key=_key)
    target_cols = time_cols or sorted(feat_cols)
    if not target_cols:
        return None
    col = target_cols[-1]

    # percentile-of-score within cohort for that column
    sid = str(student_id)
    ids = all_df["Student_ID"].astype(str)
    if sid not in set(ids):
        return None
    import numpy as np
    from scipy.stats import percentileofscore

    s = pd.to_numeric(all_df[col], errors="coerce").dropna()
    if s.empty:
        return None
    v = _to_float(all_df.loc[ids == sid, col].iloc[0])
    if v is None:
        return None
    pct_good = float(percentileofscore(s.values.tolist(), v, kind="mean"))
    topx = float(max(1.0, min(100.0, round(101.0 - pct_good, 1))))
    return topx


def build_engagement(
    observed: pd.DataFrame,
    all_df: pd.DataFrame,
    student_id: str,
    colmap_df: pd.DataFrame,
    latest_grade: str,
    summary_path: str,
) -> Dict[str, Any]:
    """出勤&守时 + 参与度：
    - attendance_rate: 汇总所有包含"attendance"的时间列求均值（跨 term/年）。
    - punctuality_rate: 优先用"punctuality"列均值；否则用 100 - 平均"tardiness"（注意 tardiness 小数→百分比）。
    - 参与度分箱：按实际 Academics 学科的 *最新* Top-X（≤30 高、≤70 中、其余低）。
    - engagement_indicator_pct: High 占比（单值）。
    - engagement_indicators（三大块）：Cognitive / Language & Literacy / STEAM & Core Academic，分别按各自学科集合的 High 占比。
    """
    def _collect_series(keys: List[str]) -> List[tuple]:
        out: List[tuple] = []
        lowmap = {c.lower(): c for c in observed.columns}
        cand = [orig for lc, orig in lowmap.items() if any(k in lc for k in keys)]
        if not cand:
            return out
        def _key(col: str) -> tuple:
            s = col.lower()
            digits = ''.join(ch for ch in s if ch.isdigit())
            y = int(digits[-4:]) if len(digits) >= 4 else 9999
            idx = s.find('term')
            t = 9
            if idx != -1:
                term_digits = ''.join(ch for ch in s[idx:] if ch.isdigit())
                if term_digits:
                    try:
                        t = int(term_digits)
                    except Exception:
                        t = 9
            return (y, t, col)
        for c in sorted(set(cand), key=_key):
            v = _to_float(observed.iloc[0][c])
            if v is not None:
                out.append((_extract_time_label(c), float(v)))
        return out

    att_series = _collect_series(["attendance"])  # [(time, value)]
    tar_series = _collect_series(["tardy", "tardiness", "late"])  # tardiness as decimal fraction
    # scale tardiness decimals to percentage values
    tar_series = [(t, v * 100.0) for t, v in tar_series]
    pun_series = _collect_series(["punctuality"])  # punctuality %

    def _overall_mean(series: List[tuple]) -> Optional[float]:
        if not series:
            return None
        vals = [v for _, v in series if v is not None]
        return round(float(np.mean(vals)), 1) if vals else None

    attendance_overall = _overall_mean(att_series)

    if pun_series:
        punctuality_overall = _overall_mean(pun_series)
        comp_from = "punctuality_columns"
    elif tar_series:
        tard_overall = _overall_mean(tar_series)
        punctuality_overall = None if tard_overall is None else round(max(0.0, 100.0 - tard_overall), 1)
        comp_from = "100 - tardiness_overall"
    else:
        punctuality_overall = None
        comp_from = None

    # --- 学科集合：用 summary 中的 Academics ---
    try:
        subjects = get_available_subjects(latest_grade, "Academics", summary_path)
    except Exception:
        subjects = colmap_df[colmap_df["Category"].astype(str).str.strip().str.lower() == "academics"]["Subject"].dropna().astype(str).unique().tolist()

    # --- 分箱 ---
    bins = {"high": [], "mid": [], "low": []}
    subj_topx_map: Dict[str, float] = {}
    for subj in subjects:
        topx = _latest_topx_for_subject(all_df, student_id, subj, colmap_df)
        if topx is None:
            continue
        subj_topx_map[subj] = topx
        if topx <= 30:
            bins["high"].append({"subject": subj, "topx": topx})
        elif topx <= 70:
            bins["mid"].append({"subject": subj, "topx": topx})
        else:
            bins["low"].append({"subject": subj, "topx": topx})

    n_total = sum(len(v) for v in bins.values())
    counts = {k: len(v) for k, v in bins.items()}
    counts["total"] = n_total
    perc = {k: (round(len(v) / n_total * 100.0, 1) if n_total else 0.0) for k, v in bins.items()}
    indicator_overall = perc["high"] if n_total else None

    # --- 三大 Engagement 指标（按学科名关键字分桶）---
    def _bucket_of(subj_name: str) -> Optional[str]:
        s = subj_name.strip().lower()
        # Language & Literacy first
        if any(k in s for k in ["english", "arabic", "language", "literacy", "reading", "writing", "spelling", "ngrt", "pte"]):
            return "Language & Literacy Indicators"
        # STEAM & Core Academic
        if any(k in s for k in ["math", "mathematics", "science", "physics", "chemistry", "biology", "steam", "technology", "engineering", "computing", "ict", "design", "robotics", "coding", "art", "arts", "music", "history", "geography", "social"]):
            return "STEAM & Core Academic Indicators"
        # Cognitive (ability-style tests / reasoning / general fallback)
        if any(k in s for k in ["cat4", "cognitive", "reasoning", "verbal", "non", "quantitative", "problem", "critical", "analysis", "abt", "gl"]):
            return "Cognitive Engagement"
        return None

    buckets: Dict[str, List[str]] = {
        "Cognitive Engagement": [],
        "Language & Literacy Indicators": [],
        "STEAM & Core Academic Indicators": [],
    }

    for subj in subjects:
        b = _bucket_of(subj)
        if b is not None:
            buckets[b].append(subj)

    # 若 Cognitive 为空，则以 *全部学科* 作为认知总体代理
    if not buckets["Cognitive Engagement"]:
        buckets["Cognitive Engagement"] = list(subjects)

    def _bucket_indicator(subj_list: List[str]) -> Optional[float]:
        vals = [subj_topx_map[s] for s in subj_list if s in subj_topx_map]
        if not vals:
            return None
        high = sum(1 for v in vals if v <= 30)
        return round(high / len(vals) * 100.0, 1)

    indicators = {
        k: _bucket_indicator(v) for k, v in buckets.items()
    }

    # 同时提供一个 display 版本（带百分号），以方便前端直接渲染
    indicators_display = {k: (f"{v:.0f}%" if isinstance(v, (int, float)) else None) for k, v in indicators.items()}

    return {
        "attendance": {
            "per_term": [{"time": t, "value": v} for t, v in att_series],
            "overall_pct": attendance_overall,
        },
        "tardiness": {
            "per_term": [{"time": t, "value": v} for t, v in tar_series],
            "overall_pct": _overall_mean(tar_series),
        },
        "punctuality": {
            "per_term": [{"time": t, "value": v} for t, v in pun_series],
            "overall_pct": punctuality_overall,
            "computed_from": comp_from,
        },
        "bins": bins,
        "bin_counts": counts,
        "bin_percentages": perc,
        "engagement_indicator_pct": indicator_overall,
        "engagement_indicator_definition": "High bin share (TopX ≤ 30)",
        "engagement_indicators": indicators,
        "Engagement Indicators": indicators_display,
    }


# -------------------------------------------------
# 3) Health: values + rating + recommendations
# -------------------------------------------------

def _find_latest_by_keywords(observed: pd.DataFrame, keywords: List[str]) -> Optional[Tuple[str, float]]:
    lowmap = {c.lower(): c for c in observed.columns}
    # prefer time-stamped columns first
    cand_cols = []
    for lc, orig in lowmap.items():
        if any(k in lc for k in keywords):
            cand_cols.append(orig)
    if not cand_cols:
        return None

    def _key(col: str):
        m = re.findall(r"(\d{4})", col)
        y = int(m[-1]) if m else 9999
        mt = re.search(r"term\s*(\d+)", col, re.I)
        t = int(mt.group(1)) if mt else 9
        return (y, t, col)

    cand_cols = sorted(set(cand_cols), key=_key)
    for c in reversed(cand_cols):
        v = _to_float(observed.iloc[0][c])
        if v is not None:
            return c, v
    return None


def _rate_sleep(hours: float) -> str:
    if hours >= 8:
        return "Excellent"
    if hours >= 7:
        return "Good"
    return "Monitor"


def _rate_activity(mins: float) -> str:
    if mins >= 60:
        return "Excellent"
    if mins >= 30:
        return "Good"
    return "Monitor"


def _rate_screen(hours: float) -> str:
    if hours <= 2:
        return "Excellent"
    if hours <= 4:
        return "Good"
    return "Monitor"


def build_health_block(observed: pd.DataFrame) -> Dict[str, Any]:
    """当前 Health 数据缺失：直接返回 *synthetic* 数值与建议。"""
    sleep_h = 8.2  # synthetic
    act_mins = 55  # synthetic
    screen_h = 2.5 # synthetic

    def _rate_sleep(hours: float) -> str:
        if hours >= 8:
            return "Excellent"
        if hours >= 7:
            return "Good"
        return "Monitor"

    def _rate_activity(mins: float) -> str:
        if mins >= 60:
            return "Excellent"
        if mins >= 30:
            return "Good"
        return "Monitor"

    def _rate_screen(hours: float) -> str:
        if hours <= 2:
            return "Excellent"
        if hours <= 4:
            return "Good"
        return "Monitor"

    sleep_rating = _rate_sleep(sleep_h)
    activity_rating = _rate_activity(act_mins)
    screen_rating = _rate_screen(screen_h)

    recommendations = {
        "continue": [
            "Excellent sleep routine - maintain ≥8 hours night sleep",
        ],
        "increase": [
            "Outdoor activities to 60 minutes daily",
        ],
        "monitor": [
            "Keep screen time ≤2 hours on school days",
        ],
    }

    return {
        "synthetic": True,
        "sleep_hours": sleep_h,
        "sleep_rating": sleep_rating,
        "physical_activity_minutes": act_mins,
        "physical_activity_rating": activity_rating,
        "screen_time_hours": screen_h,
        "screen_time_rating": screen_rating,
        "recommendations": recommendations,
    }


# -----------------------------------------------------------------
# 4) Comparative benchmarks: per-subject deltas + class average
# -----------------------------------------------------------------

def build_comparative_benchmarks(
    all_df: pd.DataFrame,
    observed: pd.DataFrame,
    student_id: str,
    latest_grade: str,
    colmap_df: pd.DataFrame,
    summary_path: str,
) -> Dict[str, Any]:
    """按 *实际 Academics 学科* 输出当前分/TopX/最新环比%/班级均值。
    与 discipline_time_series 的学科集合严格一致：若无可用特征列，也返回该学科，status=insufficient_data。
    """
    out: Dict[str, Any] = {}
    try:
        subjects = get_available_subjects(latest_grade, "Academics", summary_path)
    except Exception:
        subjects = colmap_df[colmap_df["Category"].astype(str).str.strip().str.lower() == "academics"][
            "Subject"
        ].dropna().astype(str).unique().tolist()

    sid = str(student_id)
    ids = all_df["Student_ID"].astype(str)
    if sid not in set(ids):
        # 返回所有学科占位，保持一致
        for subj in subjects:
            out[subj] = {"status": "insufficient_data"}
        return out
    srow = all_df.loc[ids == sid]

    group_cols = []
    cols_l = {c.lower(): c for c in all_df.columns}
    if "class" in cols_l:
        group_cols.append(cols_l["class"])
    if "grade" in cols_l:
        group_cols.append(cols_l["grade"])

    def _time_sorted(cols: List[str]) -> List[str]:
        def _key(col: str) -> tuple:
            s = col.lower()
            digits = ''.join(ch for ch in s if ch.isdigit())
            y = int(digits[-4:]) if len(digits) >= 4 else 9999
            idx = s.find('term')
            t = 9
            if idx != -1:
                term_digits = ''.join(ch for ch in s[idx:] if ch.isdigit())
                if term_digits:
                    try:
                        t = int(term_digits)
                    except Exception:
                        t = 9
            return (y, t, col)
        return sorted(cols, key=_key)

    for subj in subjects:
        rows = colmap_df[colmap_df["Subject"] == subj]
        feat_cols = _explode_feature_list(rows.get("Feature_in_Dot", pd.Series(dtype=str)))
        feat_cols = [c for c in feat_cols if c in all_df.columns]
        if not feat_cols:
            out[subj] = {"status": "insufficient_data"}
            continue
        time_cols = [c for c in feat_cols if (any(ch.isdigit() for ch in c) or ('term' in c.lower()))]
        cols = _time_sorted(time_cols or feat_cols)
        if not cols:
            out[subj] = {"status": "insufficient_data"}
            continue

        cur_col = cols[-1]
        prev_col = cols[-2] if len(cols) >= 2 else None
        cur = _to_float(srow.iloc[0][cur_col]) if cur_col in srow.columns else None
        prev = _to_float(srow.iloc[0][prev_col]) if prev_col and (prev_col in srow.columns) else None
        d_pct = _percent_change(prev, cur) if (prev is not None and cur is not None) else None

        # class average for current column
        if group_cols:
            try:
                mask = pd.Series([True] * len(all_df))
                for g in group_cols:
                    val = srow.iloc[0][g]
                    mask &= (all_df[g] == val)
                class_mean = pd.to_numeric(all_df.loc[mask, cur_col], errors="coerce").mean()
                class_mean = round(float(class_mean), 2) if np.isfinite(class_mean) else None
            except Exception:
                class_mean = None
        else:
            class_mean = pd.to_numeric(all_df[cur_col], errors="coerce").mean()
            class_mean = round(float(class_mean), 2) if np.isfinite(class_mean) else None

        # latest TopX
        topx = None
        try:
            from scipy.stats import percentileofscore
            s = pd.to_numeric(all_df[cur_col], errors="coerce").dropna()
            if not s.empty and (cur is not None):
                pct_good = float(percentileofscore(s.values.tolist(), cur, kind="mean"))
                topx = float(max(1.0, min(100.0, round(101.0 - pct_good, 1))))
        except Exception:
            topx = None

        out[subj] = {
            "status": "ok",
            "current_performance_raw": cur,
            "current_topx": topx,
            "pct_change_latest": d_pct,
            "class_average_raw": class_mean,
            "current_column": cur_col,
            "previous_column": prev_col,
        }

    return out
