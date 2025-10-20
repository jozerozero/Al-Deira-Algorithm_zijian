#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: helper_func.py
@time: 07/29/2025 19:10
@desc: Define helper functions for normalization and transformation
"""
import pandas as pd
from pathlib import Path
import re, sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent # Get the project root directory
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from database.configuration import CATEGORY_MAP, GRADE_ORDER


# Map grade string (e.g., 'G1') to coarse level (KG, CYCLE1, etc.)
def grade_to_coarse(grade):
    grade = str(grade).strip().upper()
    if grade.startswith("KG"):
        return "KG"
    match = re.search(r"\d+", grade)
    if match:
        g_num = int(match.group())
        if 1 <= g_num <= 5:
            return "CYCLE1"
        elif 6 <= g_num <= 8:
            return "CYCLE2"
        elif 9 <= g_num <= 12:
            return "CYCLE3"
    return "UNKNOWN"


# Extract numeric key to allow sorting of grade levels (e.g., KG1 < G1 < G10)
def extract_sort_key(grade_level):
    grade_level = str(grade_level).upper()
    if "KG" in grade_level:
        return int(grade_level.replace("KG", "")) - 10  # KG1 -> -9, KG2 -> -8
    match = re.search(r"\d+", grade_level)
    return int(match.group()) if match else 99  # fallback to large number


# Flatten multi-indexed column headers into single strings.
def flatten_columns(df):
    """
    Flatten multi-indexed DataFrame columns.
    If the second-level name is empty or 'Unnamed', only keep the first-level name.
    Otherwise join them with an underscore.
    """
    flat_cols = []
    for a, b in df.columns:
        a, b = str(a).strip(), str(b).strip()
        # 如果 b 为空 或者是 Unnamed: 开头，就忽略它
        if not b or b.lower().startswith("unnamed"):
            flat_cols.append(a)
        else:
            flat_cols.append(f"{a}_{b}")
    # 去掉列名里的多余空格
    df.columns = [' '.join(col.split()) for col in flat_cols]
    return df


# Convert grade strings to a standard format like G1, G2, etc.
def normalize_grade(grade):
    grade = str(grade).strip().upper().replace(" ", "")
    if grade.startswith("KG"): return grade
    match = re.search(r"(GRADE|GR|G)?0*(\d+)$", grade)
    return f"G{match.group(2)}" if match else grade


# Convert gender values to 0 (male), 1 (female), or None.
def normalize_gender(gender):
    g = str(gender).strip().upper()
    return 1 if g in ["F", "FEMALE"] else 0 if g in ["M", "MALE"] else None


# # Extract year, coarse level, and term from the filename.
# def parse_file_info(filename):
#     name = filename.stem
#     year, coarse, term = name.split("_")
#     return year, coarse.upper(), term


def parse_file_info(filename):
    """
    Parse cycle/coarse information from filename.
    Expected format: CYCLE1_Collection.xlsx, CYCLE2_Collection.xlsx, KG_Collection.xlsx
    
    Updated
    -------
    2025-09-02 : Modified to only extract `coarse` from filename.
    """
    name = filename.stem  # e.g., "CYCLE1_Collection"
    coarse = name.split("_")[0].upper()  # "CYCLE1"
    return coarse

def parse_sheet_info(sheet_name):
    """
    Parse term and year information from sheet name.
    Expected format: Term1_2324, Term2_2425, etc.
    
    Updated
    -------
    2025-09-02 : Added to support parsing year and term from sheet names.
    """
    term, year = sheet_name.split("_")  # e.g., "Term1", "2324"
    return year, term


# Rename columns based on time-invariance and feature type with year/term tags.
def rename_columns(df, year, term, coarse_level):
    new_cols = []
    for col in df.columns:
        parts = col.split("_", 1)
        if len(parts) != 2:
            new_cols.append(col)
            continue
        prefix, suffix = parts[0], parts[1]
        if prefix in CATEGORY_MAP[coarse_level]["time_invariant_feat"]:
            renamed = suffix
        elif prefix in CATEGORY_MAP[coarse_level]["yearly_change_feat"]:
            renamed = f"{prefix}_{suffix}_{year}"
        elif prefix in CATEGORY_MAP[coarse_level]["termly_change_feat"]:
            renamed = f"{prefix}_{suffix}_{year}_{term}"
        else:
            renamed = col
        new_cols.append(renamed)
    df.columns = new_cols
    return df


# ---- 仅新增/改动：rename_columns 增加 add_time_info 参数（默认 True，保持向后兼容）----
def rename_columns_g8(df, year, term, coarse_level, add_time_info: bool = True):
    new_cols = []
    for col in df.columns:
        parts = col.split("_", 1)
        if len(parts) != 2:
            new_cols.append(col)
            continue
        prefix, suffix = parts[0], parts[1]
        if prefix in CATEGORY_MAP[coarse_level]["time_invariant_feat"]:
            renamed = suffix
        elif prefix in CATEGORY_MAP[coarse_level]["yearly_change_feat"]:
            renamed = f"{prefix}_{suffix}_{year}" if add_time_info else f"{prefix}_{suffix}"
        elif prefix in CATEGORY_MAP[coarse_level]["termly_change_feat"]:
            renamed = f"{prefix}_{suffix}_{year}_{term}" if add_time_info else f"{prefix}_{suffix}"
        else:
            renamed = col
        new_cols.append(renamed)
    df.columns = new_cols
    return df


def get_latest_grade(grades: list[str]) -> str:
    """Return the latest grade from a list using GRADE_ORDER mapping."""
    return max(grades, key=lambda g: GRADE_ORDER.get(g, 0))


_NA_PATTERNS = [r"^\s*$", r"^-+$", r"^—+$", r"^#N/A$", r"^#DIV/0!$"]
def clean_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply consistent cleaning rules for student/group DataFrames."""
    df.rename(columns=lambda c: _fix_colname(c), inplace=True)
    df = clean_column_names(df)

    # 统一缺失值（空白、-、#N/A、#DIV/0!）
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(obj_cols) > 0:
        df[obj_cols] = (
            df[obj_cols]
            .apply(lambda s: s.astype("string").str.strip())
            .replace(_NA_PATTERNS, pd.NA, regex=True)
        )

    # YES/NO → 1/2
    yes_no_cols = df.columns[
        df.apply(lambda col: set(pd.Series(col, dtype="object").dropna().astype(str).str.upper()) <= {"YES", "NO"})
    ]
    for c in yes_no_cols:
        df[c] = df[c].astype("string").str.upper().map({"YES": 1, "NO": 2})

    # BELOW/INLINE/ABOVE → 1/2/3
    bia_cols = df.columns[
        df.apply(lambda col: set(pd.Series(col, dtype="object").dropna().astype(str).str.upper()) <= {"BELOW", "INLINE", "ABOVE"})
    ]
    for c in bia_cols:
        df[c] = df[c].astype("string").str.upper().map({"BELOW": 1, "INLINE": 2, "ABOVE": 3})

    df.infer_objects(copy=False)
    df.dropna(axis=1, how="all", inplace=True)
    return df


def _fix_colname(col: str) -> str:
    replacements = [
        (r"Attendance_Attendance_", "Attendance_"),
        (r"RWI_Summary_", "RWI_"),
        (r"RWI_RWI_", "RWI_"),
        (r"GL CAT4 - External Assessments_CAT4 ", "GL_CAT4_"),                      
        (r"SOCIAL STUDIES BENCHMARKING TEST_SSBT Beginning of the Year", "SSBT_BOY"),             
        (r"SOCIAL STUDIES BENCHMARKING TEST_SSBT End of the Year", "SSBT_EOY"),                      
        (r"_PG_", "_"),                   
        (r"_Value_", "_"),                     
        (r"GL PTE - External Assessments_BOY-PTE SAS", "GL_PTE_BOY"),
        (r"GL PTE - External Assessments_EOY-PTE SAS", "GL_PTE_EOY"),
        (r"GL PTM - External Assessments_BOY-PTM SAS", "GL_PTM_BOY"),
        (r"GL PTM - External Assessments_EOY-PTM SAS", "GL_PTM_EOY"),
        (r"GL NGRT - EXTERNAL ASSESSMENT_GL NGRT \(FORM A\) - SAS", "GL_NGRT_FORMA"),
        (r"GL NGRT - EXTERNAL ASSESSMENT_GL NGRT \(FORM B\) - SAS", "GL_NGRT_FORMB"),
        (r"GL PASS - EXTERNAL SURVEY_General work ethic", "GL_PASS_Response_to_learning"),
        (r"GL PASS - EXTERNAL SURVEY_Self-regard as a learner", "GL_PASS_Learner_self_worth"),
        (r"GL PASS - EXTERNAL SURVEY_Confidence in learning", "GL_PASS_Preparedness_for_learning"),
        (r"GL PASS - EXTERNAL SURVEY_Perceived learning capabilities", "GL_PASS_Response_to_learning"),
        (r"GL PASS - EXTERNAL SURVEY_Learner self-worth", "GL_PASS_Learner_self_worth"),
        (r"GL PASS - EXTERNAL SURVEY_Preparedness for learning", "GL_PASS_Preparedness_for_learning"),
        (r"GL PASS - EXTERNAL SURVEY_Response to learning", "GL_PASS_Response_to_learning"),
        (r"English Language_PG", "English_Language"),
        (r"Arabic Language_PG", "Arabic_Language"),
        (r"Islamic Education_PG", "Islamic_Education"),
        (r"UAE Social Studies_PG", "UAE_Social_Studies"),
        (r"Physical Education \(PE\)_", "PE_"),
        (r"ASQ3_Communication skill", "ASQ3_Communication_skill"),
        (r"ASQ3_Gross motor skills", "ASQ3_Gross_motor_skills"),
        (r"ASQ3_Fine motor skills", "ASQ3_Fine_motor_skills"),
        (r"ASQ3_Problem solving skills", "ASQ3_Problem_solving_skills"),
        (r"ASQ3_Social personal skills", "ASQ3_Social_personal_skills"),
        (r"EAL PROGRAM - CEFR LEVEL_", "EAL_"),
        (r"Language, Literacy & Communication A", "Language_Literacy_Communication_A"),
        (r"Math, Physical & Natural Environment", "Math_Physical_Natural_Environment"),
        (r"Socio, Emotional & Values Development", "Socio_Emotional_Values_Development"),
        (r"PE, Music, and Movement", "PE_Music_Movement"),
        (r"Language, Literacy & Communication E", "Language_Literacy_Communication_E"),
        (r"NWEA MAP SPRING_LANGUAGE - PERCENTILE SCORE_", "NWEA_Language_percentile_"),
        (r"NWEA MAP SPRING_LANGUAGE - RIT SCORE_", "NWEA_Language_RIT_"),
        (r"NWEA MAP SPRING_MATHEMATICS - PERCENTILE SCORE_", "NWEA_Mathematics_percentile_"),
        (r"NWEA MAP SPRING_MATHEMATICS - RIT SCORE_", "NWEA_Mathematics_RIT_"),
        (r"NWEA MAP SPRING_SCIENCE - PERCENTILE SCORE_", "NWEA_Science_percentile_"),
        (r"NWEA MAP SPRING_SCIENCE- RIT SCORE_", "NWEA_Science_RIT_"),
        (r"NWEA MAP SPRING_READING - PERCENTILE SCORE_", "NWEA_Reading_percentile_"),
        (r"NWEA MAP SPRING_READING - RIT SCORE_", "NWEA_Reading_RIT_"),
        (r"EAL PROGRAM - CEFR LEVEL_Languge Proficiency Based on Current Target Level_", "EAL_LP Based on Current Target_"),
        (r"EAL PROGRAM - CEFR LEVEL_Language Proficiency Average Points_", "EAL_LP Average Points_"),
        (r"ABT READING LEVEL_ABT Beginning of the Year", "ABT_BOY"),
        (r"ABT READING LEVEL_ABT End of the Year", "ABT_EOY"),
        (r"Achieve 3000_Pre-test Lexile", "Achieve 3K_Pretest"),
        (r"Achieve 3000_Current Lexile \(.*?\)", "Achieve 3K_Current"),
        (r"Achieve 3000_ADEK \(MOE\)/ KBZA", "Achieve 3K_ADEK"),
    ]
    for pattern, repl in replacements:
        col = re.sub(pattern, repl, col)
    return col

def clean_column_names(df):
    import re, unicodedata
    def clean(col):
        col = str(col)
        col = col.replace(',', '')      
        col = col.replace('&', '')        
        col = re.sub(r'[\u002d\u2010-\u2015\u2212]', '_', col)  
        col = re.sub(r'[()/\.\s\n\t]+', '_', col)             
        col = ''.join(c for c in col if unicodedata.category(c)[0] != 'C') 
        col = re.sub(r'_+', '_', col)    
        col = col.strip('_')           
        return col
    df.columns = [clean(col) for col in df.columns]
    return df