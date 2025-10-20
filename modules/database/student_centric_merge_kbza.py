"""
This script processes uploaded Excel files containing student data across multiple terms and grade levels.
It cleans and merges them into individual student profiles, grade-level groups, and coarse-level groups,
while also exporting summary JSONs for later causal modeling.
"""

import pdb
import re, json
from pathlib import Path
from collections import defaultdict
import pandas as pd
import sys
import argparse
import logging
PROJECT_ROOT = Path(__file__).resolve().parent.parent # Get the project root directory
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from database.configuration import CATEGORY_MAP, DROP_KEYWORDS, EAL_SUBCOLS_TO_REMOVE, GRADE_ORDER
from database.helper_func import (
    grade_to_coarse,
    extract_sort_key,
    flatten_columns,
    normalize_grade,
    normalize_gender,
    parse_file_info,
    rename_columns,
    clean_column_names,
    rename_columns_g8,
    parse_sheet_info,
    get_latest_grade,
    clean_subset
    )


# -------------------------- Argument Parsing --------------------------
parser = argparse.ArgumentParser(description="Process student data from Excel files.")
parser.add_argument("--iteration", type=str, default='template/kbza', help='dataset iteration folder name, e.g. 3rd_iteration')
args = parser.parse_args()
target_path = args.iteration

# logging
log_path = Path(f"./dataset/{target_path}/run_log.txt")
log_path.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)  # 同时打印到终端
    ]
)

# === Step 1: Define input/output directory structure ===
input_dir = Path(f"./dataset/{target_path}/upload")
individual_dir = Path(f"./dataset/{target_path}/individual")
group_grade_dir = Path(f"./dataset/{target_path}/group/grade")
group_coarse_dir = Path(f"./dataset/{target_path}/group/coarse")
for p in (individual_dir, group_grade_dir, group_coarse_dir):
    p.mkdir(parents=True, exist_ok=True)

# === Step 2: Initialize data containers ===
student_data = defaultdict(dict)  # Store all features per student
grade_history = defaultdict(list)  # Maintain grade history per student
coarse_to_students = defaultdict(set)  # Coarse level → set of students
coarse_latest_timeinv_cols = {}  # For each student, track time-invariant column order

#---------------------------------- Save individual files --------------------------
#  === Step 3: Load, clean, and merge data from uploaded Excel files ===
for file in sorted(input_dir.glob("*.xlsx")):
    if file.name.startswith("~$"):
        continue  # 跳过临时文件
    
    # 从文件名解析 coarse (e.g., "CYCLE1_Collection.xlsx" -> "CYCLE1")
    coarse = parse_file_info(file)
    # 遍历文件内所有 sheet
    xls = pd.ExcelFile(file)
    
    for sheet in xls.sheet_names:
        # 从 sheet 名提取 year 和 term (e.g., "Term1_2324" -> "2324", "Term1")
        year, term = parse_sheet_info(sheet)
        # Load multi-indexed Excel sheet and flatten columns
        df = pd.read_excel(file, sheet_name=sheet, header=[0, 1])
        df = flatten_columns(df)
        # Rename columns based on coarse level and term/year (to track longitudinal features)
        df = rename_columns(df, year, term, coarse)
        # Drop columns with unwanted keywords
        drop_cols = []
        for col in df.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in DROP_KEYWORDS):
                drop_cols.append(col)
            elif any(sub in col_lower for sub in EAL_SUBCOLS_TO_REMOVE):
                drop_cols.append(col)
        df.drop(columns=list(set(drop_cols)), inplace=True)

        if df.columns.duplicated().any():
            logging.info(f" Duplicated columns in file: {file.name}, sheet: {sheet}, skipped.")
            continue
        
        # 查找列名里含有关键字的列
        sid_cols = [c for c in df.columns if "student id" in c.lower()]
        grade_cols = [c for c in df.columns if "grade level" in c.lower()]
        # 检查必需列是否缺失
        if not sid_cols or not grade_cols:
            logging.info(f" Skipped {file.name}, sheet {sheet}: Missing Student ID or Grade Level")
            continue

        # 取第一个匹配的列作为实际使用列，标准化学生 ID 和年级列
        sid_col, grade_col = sid_cols[0], grade_cols[0]
        df["Student ID"] = df[sid_col].astype(str).str.strip()
        df["Grade Level"] = df[grade_col].astype(str).str.strip().apply(normalize_grade)
        df["Gender"] = df.get("Gender", pd.Series([None] * len(df))).apply(normalize_gender)
        
        # 逐行读取数据
        for _, row in df.iterrows():
            sid = row["Student ID"]
            grade = row["Grade Level"]
            grade_history[sid].append(grade)
            latest_grade = get_latest_grade(grade_history[sid])
            coarse_latest = grade_to_coarse(latest_grade)

            # Store non-empty values from the current row into student_data
            for col, val in row.items():
                if pd.isna(val) or val == "-":
                    continue
                student_data[sid][col] = val

            # If first time encountering this student, record time-invariant cols
            if sid not in coarse_latest_timeinv_cols:
                timeinv_cols = []
                for col in df.columns:
                    prefix = col.split("_")[0]
                    if prefix in CATEGORY_MAP[coarse_latest]["time_invariant_feat"]:
                        timeinv_cols.append(col)
                coarse_latest_timeinv_cols[sid] = timeinv_cols

#---------------------------------- Save individual files --------------------------
# GL_PREFIXES = ["GL PTE", "GL PTM", "GL PTS", "NGRT", "GL PASS", "GL CAT4"]
# for file in sorted(input_dir.glob("*.xlsx")):
#     if file.name.startswith("~$"):
#         continue
#     coarse = parse_file_info(file)
#     xls = pd.ExcelFile(file)
#     for sheet in xls.sheet_names:
#         if sheet == "TEMP":
#             continue
#         if sheet != "Term1_2425":   # 只处理 Term1_2425
#             continue
#         year, term = parse_sheet_info(sheet)
#         df = pd.read_excel(file, sheet_name=sheet, header=[0, 1])
#         df = flatten_columns(df)

#         # 只保留需要的列（指定 GL 列 + 下游需要的基础列）
#         essential_cols = [c for c in df.columns if ("student id" in c.lower()) or ("grade level" in c.lower()) or ("gender" in c.lower())]
#         gl_cols = [c for c in df.columns if any(c.startswith(p) for p in GL_PREFIXES)]
#         df = df[list(dict.fromkeys(gl_cols + essential_cols))]  # 去重并保持顺序
#         # 不附加 year/term 信息（仅对本次 Term1_2425 的这些列）
#         df = rename_columns_g8(df, year, term, coarse, add_time_info=False)

#         # 其余逻辑保持不变 ↓
#         drop_cols = []
#         for col in df.columns:
#             col_lower = col.lower()
#             if any(kw in col_lower for kw in DROP_KEYWORDS):
#                 drop_cols.append(col)
#             elif any(sub in col_lower for sub in EAL_SUBCOLS_TO_REMOVE):
#                 drop_cols.append(col)
#         df.drop(columns=list(set(drop_cols)), inplace=True)

#         if df.columns.duplicated().any():
#             logging.info(f" Duplicated columns in file: {file.name}, sheet: {sheet}, skipped.")
#             continue

#         sid_cols = [c for c in df.columns if "student id" in c.lower()]
#         grade_cols = [c for c in df.columns if "grade level" in c.lower()]
#         if not sid_cols or not grade_cols:
#             logging.info(f" Skipped {file.name}, sheet {sheet}: Missing Student ID or Grade Level")
#             continue

#         sid_col, grade_col = sid_cols[0], grade_cols[0]
#         df["Student ID"] = df[sid_col].astype(str).str.strip()
#         df["Grade Level"] = df[grade_col].astype(str).str.strip().apply(normalize_grade)
#         df["Gender"] = df.get("Gender", pd.Series([None] * len(df))).apply(normalize_gender)

#         for _, row in df.iterrows():
#             sid = row["Student ID"]
#             grade = row["Grade Level"]
#             grade_history[sid].append(grade)
#             latest_grade = get_latest_grade(grade_history[sid])
#             coarse_latest = grade_to_coarse(latest_grade)
#             for col, val in row.items():
#                 if pd.isna(val) or val == "-":
#                     continue
#                 student_data[sid][col] = val
#             if sid not in coarse_latest_timeinv_cols:
#                 timeinv_cols = []
#                 for col in df.columns:
#                     prefix = col.split("_")[0]
#                     if prefix in CATEGORY_MAP[coarse_latest]["time_invariant_feat"]:
#                         timeinv_cols.append(col)
#                 coarse_latest_timeinv_cols[sid] = timeinv_cols
#---------------------------------- Save individual files --------------------------

# === Step 4: Save individual student files (one row per student) ===
for sid, feat_dict in student_data.items():
    # Create a single-row DataFrame for this student from their feature dictionary
    df = pd.DataFrame([feat_dict])
    df = clean_subset(df)
    
    # Reorder columns so that time-invariant features appear first
    timeinv_cols = coarse_latest_timeinv_cols.get(sid, [])
    ordered_cols = timeinv_cols + [c for c in df.columns if c not in timeinv_cols]
    df = df[ordered_cols]
    
    # Save this student's data to an individual CSV file
    df.to_csv(individual_dir / f"{sid}.csv", index=False)

# -------------------------- Save group/grade --------------------------
latest_grade_to_sids = defaultdict(list)
# Build a mapping from the latest grade level to the list of students in that grade
for sid, grades in grade_history.items():
    latest_grade = get_latest_grade(grade_history[sid])
    latest_grade_to_sids[latest_grade].append(sid)

# we need to manually drop some columns for certain grades because of the huge missing rate
DROP_COLS_BY_GRADE = {
    "G11": [
        "Science_Biology_2324_Term1",
        "Science_Health_2324_Term1",
        "Science_Biology_2324_Term2",
        "Science_Health_2324_Term2",
        "Science_Biology_2324_Term3",
        "Science_Health_2324_Term3",
        "STEAM_CCDI_2425_Term1",
        "STEAM_CCDI_2425_Term2",
        "STEAM_CCDI_2425_Term3",
    ],
    "G12": [
        "STEAM_CCDI_2425_Term1",
        "STEAM_CCDI_2425_Term2",
        "STEAM_CCDI_2425_Term3",
        "NGRT_FORM_B_2425",
    ],
}

# === Step 5: Save group files by latest grade level ===
for grade, sids in latest_grade_to_sids.items():
    # Create a DataFrame containing all students in this latest grade
    subset = pd.DataFrame([student_data[s] for s in sids])
    subset = clean_subset(subset)

    # NEW: 按年级定向删除指定列（仅删除真正存在的列，避免报错）
    drop_list = DROP_COLS_BY_GRADE.get(str(grade), None)
    if drop_list:
        actual_to_drop = [c for c in drop_list if c in subset.columns]
        if actual_to_drop:
            subset = subset.drop(columns=actual_to_drop)
            logging.info(f"[GROUP-GRADE] {grade}: dropped {len(actual_to_drop)} cols")

    # Save the grade-level group file
    subset.to_csv(group_grade_dir / f"{grade}.csv", index=False)
    logging.info(f"[GROUP-GRADE] Saved {grade}.csv - shape: {subset.shape}")


# -------------------------- Save group/coarse --------------------------
# Build a mapping from student_id -> latest grade level (last occurrence in grade_history)
latest_grade_map = {sid: get_latest_grade(grades) for sid, grades in grade_history.items() if grades}
coarse_to_students = defaultdict(list)
for sid, latest_grade in latest_grade_map.items():
    coarse = grade_to_coarse(latest_grade)
    coarse_to_students[coarse].append(sid)

# === Step 6: Save group files by latest coarse level ===
for coarse, sids in coarse_to_students.items():
    # Build a DataFrame where each row is one student in this coarse group
    subset = pd.DataFrame([student_data[s] for s in sids])
    subset = clean_subset(subset)
    
    # Optional: sort rows by "Grade Level" using a custom sort key, if present
    if "Grade Level" in subset.columns:
        subset = subset.sort_values(by="Grade Level", key=lambda col: col.map(extract_sort_key))
    subset.to_csv(group_coarse_dir / f"{coarse}.csv", index=False)
    logging.info(f"[GROUP-COARSE] Saved {coarse}.csv - shape: {subset.shape}")


# === Step 7: Save student-to-grade and student-to-coarse mappings as JSON ===
Path(f"./dataset/{target_path}/json").mkdir(parents=True, exist_ok=True)
with open(f"./dataset/{target_path}/json/student_to_grade_history.json", "w", encoding="utf-8") as f:
    json.dump(dict(grade_history), f, indent=2, ensure_ascii=False)

student_to_coarse = {
    sid: grade_to_coarse(max(grades, key=lambda g: GRADE_ORDER.get(g, 0)))
    for sid, grades in grade_history.items() if grades
}
with open(f"./dataset/{target_path}/json/student_to_coarse.json", "w", encoding="utf-8") as f:
    json.dump(student_to_coarse, f, indent=2, ensure_ascii=False)
