import os
import numpy as np
import pandas as pd
import json
import torch
import random
import logging
import sys
from typing import Tuple, List
from datetime import datetime
from pathlib import Path
from typing import Tuple
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.colors as mcolors
from matplotlib import colormaps
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
from modules.database.configuration import GRADE_ORDER
from modules.module1_causal_graph.m1_utils.utils_cit import CITestRunner, run_scatterplot, plot_heatmap
from modules.module1_causal_graph.m1_utils.utils_clean import get_category_mapping


class StreamToLogger:
    def __init__(self, logger, log_level=logging.INFO):
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ''

    def write(self, buf):
        for line in buf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())

    def flush(self):
        pass


def setup_logging(log_dir: Path, student_id: str, latest_grade: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    log_path = log_dir / f'{latest_grade}_{student_id}_{timestamp}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout)
        ]
    )

    sys.stdout = StreamToLogger(logging.getLogger(), logging.INFO)
    sys.stderr = StreamToLogger(logging.getLogger(), logging.ERROR)

    return log_path


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def grade_to_cycle(latest_grade: str) -> str:
    """
    Map latest_grade to cycle.

    Rules:
    - KG1/KG2 → KG
    - G1–G5   → CYCLE1
    - G6–G8   → CYCLE2
    - G9–G12  → CYCLE3
    """
    if latest_grade in ["KG1", "KG2"]:
        return "KG"

    if latest_grade.startswith("G"):
        try:
            grade_num = int(latest_grade[1:])
        except ValueError:
            raise ValueError(f"Invalid grade format: {latest_grade}")

        if 1 <= grade_num <= 5:
            return "CYCLE1"
        elif 6 <= grade_num <= 8:
            return "CYCLE2"
        elif 9 <= grade_num <= 12:
            return "CYCLE3"
        else:
            raise ValueError(f"Grade number out of range: {latest_grade}")

    raise ValueError(f"Unknown grade: {latest_grade}")


def drop_perfectly_correlated(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop perfectly correlated numeric columns (|corr| == 1).
    Essential identifier and metadata columns are protected from dropping.
    Returns the cleaned DataFrame and list of dropped columns.
    """
    # Essential columns that should never be dropped (identifiers, metadata, etc.)
    PROTECTED_COLUMNS = {
        'Student_ID', 'Student ID', 'Grade_Level', 'Grade Level', 'DOB', 'Name', 'Surname', 
        'Gender', 'Email', 'Cycle', 'Grade', 'Student', 'ID'
    }
    
    numeric_df = df.select_dtypes(include=[np.number])  # Only numeric columns
    if numeric_df.empty:
        return df, []  # Nothing to drop

    corr_matrix = numeric_df.corr().abs()
    cols_to_drop = set()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    for col in upper.columns:
        to_drop = [row for row, val in upper[col].items() if val == 1.0]
        for drop_col in to_drop:
            # Protect essential columns from being dropped
            if drop_col in PROTECTED_COLUMNS:
                print(
                    f"\nColumn '{drop_col}' is perfectly linearly correlated with '{col}', "
                    f"but '{drop_col}' is protected - skipping drop."
                )
                continue
                
            if drop_col not in cols_to_drop and col not in cols_to_drop:
                cols_to_drop.add(drop_col)
                print(
                    f"\nColumn '{drop_col}' is perfectly linearly correlated with '{col}', "
                    f"dropping '{drop_col}'."
                )

    if cols_to_drop:
        df = df.drop(columns=list(cols_to_drop))
    return df, sorted(cols_to_drop)


def load_kbza(dataset, latest_grade, data_path, module="module1", fillna='median'):
    """
    Load KBZA dataset, clean columns, convert to numeric, handle missing values,
    and optionally drop perfectly correlated features.

    Parameters
    ----------
    dataset : str
        Dataset identifier.
    latest_grade : str
        The latest grade label.
    data_path : Path or str
        Path to the input CSV file.
    module : str, default="module1"
        Processing mode ("module1", "module2", "module3", "module4").
    fillna : str or None, default="median"
        Missing value handling strategy. One of {"linear", "ffill", "bfill", "median"} or None.

    Returns
    -------
    df : pd.DataFrame
        Cleaned DataFrame after preprocessing.
    df_fill : pd.DataFrame or None
        DataFrame after missing value handling (if applicable).
    category_to_features : dict or None
        Mapping from category to feature list (only for module1).
    feature_to_color : dict or None
        Mapping from feature to color (only for module1).
    dropped_cols : list
        List of dropped columns due to perfect correlation.
    """
    df = pd.read_csv(data_path)

    if "Gender" in df.columns:
        # 如果不是仅包含 {0,1}，才做映射
        unique_vals = set(df["Gender"].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            df["Gender"] = (
                df["Gender"].astype(str).str.strip().str.lower()
                .replace({
                    "f": 0, "female": 0,
                    "m": 1, "male": 1
                })
            )
            df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")
        
    # -----------------------------------------------------
    # Handle column drops depending on the module
    # -----------------------------------------------------
    if module in {"module2", "module3", "module4"}:
        drop_cols = ["email"]
    elif module == "module1":
        drop_cols = ["name", "surname", "dob", "cycle", "email", "grade_level", "student_id"]
    else:
        raise ValueError(f"Unknown module: {module}")

    df = df.drop(columns=[c for c in df.columns if c.lower() in drop_cols], errors="ignore")
    df = df.loc[:, df.nunique() > 1] # Drop constant columns
    
    exclude_cols = {"DOB", "Name", "Surname"} # Numeric conversion (exclude DOB/Name/Surname)
    df = df.apply(lambda col: pd.to_numeric(col, errors="coerce") 
                if col.name not in exclude_cols else col)

    # -----------------------------------------------------
    # Handle missing values (only for module1)
    # -----------------------------------------------------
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
        
    # -----------------------------------------------------
    # Drop perfectly correlated columns
    # -----------------------------------------------------
    df_fill, dropped_cols = drop_perfectly_correlated(df_fill)
    if dropped_cols:
        df = df.drop(columns=dropped_cols, errors="ignore")

    # -----------------------------------------------------
    # Module1 requires category-to-feature and color mapping
    # -----------------------------------------------------
    if module == "module1":
        labels_all = df.columns.tolist()
        category_to_features = get_category_mapping(dataset, labels_all)

        n_colors = len(category_to_features)
        base_cmap = colormaps["Pastel2"]
        cmap = base_cmap.resampled(n_colors)
        category_to_color = {
            category: mcolors.to_hex(cmap(i)) for i, category in enumerate(category_to_features)
        }
        feature_to_color = {
            feature: category_to_color[category]
            for category, features in category_to_features.items()
            for feature in features
        }
        return df, df_fill, category_to_features, feature_to_color, dropped_cols

    # -----------------------------------------------------
    # For module2/3/4: return with None for module1-only outputs
    # -----------------------------------------------------
    return df, None, None, None, dropped_cols


# ---------------------------
#  CI test & visualizations
# ---------------------------
def visualize_ci_and_plots(
    df: pd.DataFrame,
    dataset: str,
    latest_grade: str,
    out_root: Path | str = "./modules/module1_causal_graph/result",
    overwrite: bool = False,
    save_pairwise_scatter: bool = False,
):
    # （可选）奇异性检查
    # problems = detect_singular_pairs(df.values, var_names=df.columns.tolist(), max_cond_size=2)
    # for X, Y, S in problems:
    #     print(f"Singular matrix detected for X={X}, Y={Y}, cond={S}")

    out_root = Path(out_root)
    pdf_dir = out_root / dataset / "scatterplot" / latest_grade
    pdf_dir.mkdir(parents=True, exist_ok=True)

    scatterplot_path = pdf_dir / "scatterplot.pdf"
    heatmap_path = pdf_dir / "heatmap.pdf"
    # scatterplot_path = f"./result/{dataset}/scatterplot/{latest_grade}/scatterplot.pdf"
    # heatmap_path = f"./result/{dataset}/scatterplot/{latest_grade}/heatmap.pdf"

    # 若已经存在且不覆盖 -> 跳过
    if (scatterplot_path.exists() and heatmap_path.exists()):
        print("Skip ploting the scatterplot and heatmap")
        return

    citest_runner = CITestRunner(df.values)
    fisherz_matrix = citest_runner.run_csl("mvfisherz_var")
    # rci_matrix = citest_runner.run_csl("rcit")
    # hsic_matrix = citest_runner.run_hsic()
    rci_matrix = None
    hsic_matrix = None
    run_scatterplot(df, dataset, latest_grade, fisherz_matrix, hsic_matrix, rci_matrix, scatterplot_path)
    plot_heatmap(dataset, latest_grade, fisherz_matrix, heatmap_path)
    
    # # -------------------------
    # # New: Save scatterplots
    # # -------------------------
    if save_pairwise_scatter:
        scatter_dir = pdf_dir
        plotted_pairs = set()
        for i, col1 in enumerate(df.columns):
            col1_dir = scatter_dir / col1
            col1_dir.mkdir(parents=True, exist_ok=True)
            for j, col2 in enumerate(df.columns):
                if i == j or (col2, col1) in plotted_pairs:
                    continue
                plotted_pairs.add((col1, col2))
                fig_path = col1_dir / f"{col2}.png"
                plt.figure(figsize=(4, 4))
                plt.scatter(df[col1], df[col2], s=10, alpha=0.6)
                plt.xlabel(col1)
                plt.ylabel(col2)
                plt.tight_layout()
                plt.savefig(fig_path)
                plt.close()
    else:
        print(f"[Scatterplot] Directory already exists: {pdf_dir}, skip drawing.")
        

def prepare_paths(iteration: str, student_id: str, root: str = "./dataset") -> Tuple[str, Path, Path, Path]:
    """
    Build paths and retrieve the latest grade for the given student.

    Returns
    -------
    latest_grade : str
        Most recent grade recorded for the student.
    class_csv : Path
        Path to the grade-level CSV that will be analysed.
    student_to_grade_path : Path
        Path to the JSON file mapping students to grade histories.
    personal_csv : Path
        Path to the individualized CSV that will be analysed.
        
    Raises
    ------
    ValueError
        If the student_id does not exist in the mapping.
    """
    # import pdb; pdb.set_trace()
    base_dir = Path(root) / iteration
    student_to_grade_path = base_dir / "kbza" / "json" / "student_to_grade_history.json"
    
    with open(student_to_grade_path, "r", encoding="utf-8") as f:
        student_to_grade = json.load(f)

    if student_id not in student_to_grade:
        raise ValueError(f"Student ID {student_id} not found in student_to_grade")

    grades = student_to_grade[student_id]
    if not grades:
        raise ValueError(f"No grade history found for Student ID {student_id}")

    latest_grade = max(grades, key=lambda g: GRADE_ORDER.get(g, 0))
    class_csv = base_dir / "kbza" / "group" / "grade" / f"{latest_grade}.csv"
    personal_csv = base_dir / "kbza" / "individual" / f"{student_id}.csv"

    return latest_grade, class_csv, student_to_grade_path, personal_csv


def prepare_super_paths(iteration: str, student_id: str, root: str = "./dataset") -> Tuple[str, Path, Path, Path]:
    base_dir = Path(root) / "template"
    super_path = base_dir / "kbza" / "group" / "grade" / "merged_all_grades.csv"
    return super_path


def load_cusp(dataset, data_path):
    from modules.module1_causal_graph.m1_config.config_cusp import COLUMN_DROP
    df = pd.read_csv(data_path)
    df = df.apply(pd.to_numeric, errors='coerce')
    df = clean_column_names(df)
    df = df.drop(columns=COLUMN_DROP, errors="ignore")
    # # -- Clean column names
    # df.rename(columns=lambda c: _fix_colname(c), inplace=True)

    binary_cols = ['Pupil_Premium', 'English_as_an_Additional_Language']
    existing_binary_cols = [col for col in binary_cols if col in df.columns]
    if len(existing_binary_cols) == 2:
        for col in existing_binary_cols:
            df[col] = df[col].map({0: 1, 1: 2})
    print(f"Processing {data_path.name} | shape: {df.shape}")

    labels_all = df.columns.tolist()
    category_to_features = get_category_mapping(dataset, labels_all)

    n_colors = len(category_to_features)
    base_cmap = colormaps["Pastel2"]
    cmap = base_cmap.resampled(n_colors)
    category_to_color = {category: mcolors.to_hex(cmap(i)) for i, category in enumerate(category_to_features)}
    feature_to_color = {
        feature: category_to_color[category]
        for category, features in category_to_features.items()
        for feature in features
    }
    
    # Takes long time, so skip for now
    # scatterplot_path = f"../result/{dataset}/scatterplot/scatterplot.pdf"
    # heatmap_path = f"../result/{dataset}/scatterplot/heatmap.pdf"
    # if os.path.exists(scatterplot_path) and os.path.exists(heatmap_path):
    #     print("Skip ploting the scatterplot and heatmap")
    # else:
    #     citest_runner = CITestRunner(df.values)
    #     fisherz_matrix = citest_runner.run_csl("mvfisherz_var")
    #     # rci_matrix = citest_runner.run_csl("rcit")
    #     # hsic_matrix = citest_runner.run_hsic()
    #     rci_matrix = None
    #     hsic_matrix = None
    #     latest_grade = None
    #     run_scatterplot(df, dataset, latest_grade, fisherz_matrix, hsic_matrix, rci_matrix)
    #     plot_heatmap(dataset, latest_grade, fisherz_matrix)

    return df, category_to_features, feature_to_color