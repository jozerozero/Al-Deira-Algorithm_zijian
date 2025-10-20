"""
Counterfactual Student Outcome Analysis (3-file workflow)

Outputs three kinds of JSON:
1) CATALOG (static): per-variable basics and allowable ranges, independent of any target choices.
2) FORWARD (per target): after user selects a target & value, compute direct-children effects.
   File key = {student_id, target, value}
3) INVERSE (per parent): after user selects a parent for a given target, suggest actions.
   File key = {student_id, target, value, parent}

Legacy JSON keys preserved:
- "(forward) simulated_success_threats"
- "(inverse) actions_to_be_taken"
"""
import pdb, traceback
from pathlib import Path
import sys, argparse, json
from typing import Dict, Any, List, Tuple
import pandas as pd
pd.set_option("future.no_silent_downcasting", True)
# --- Project root ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# --- Project modules (use your originals) ---
from module1_causal_graph.m1_utils.utils_main import prepare_paths, load_kbza, grade_to_cycle
from module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from module3_counterfactual_machine.m3_utils.utils_main import (
    prepare_causal_matrix, 
    _add_error, 
    parse_targets_arg,
    enforce_max,
    build_catalog,
    get_neighbors,
    clip_int_to_range
    )
from module3_counterfactual_machine.counterfactual_lib.counterfactual_model import return_msg

# ==============================
# Backward-Compatible Helper Functions
# ==============================

def load_column_mappings_safely(dataset: str = "kbza") -> pd.DataFrame:
    """
    Load column mappings if available, return None if not found.
    Handles case sensitivity issues by trying multiple path variations.
    """
    potential_paths = [
        f"result/{dataset.upper()}/metadata/column_mappings.csv",  # KBZA
        f"result/{dataset.lower()}/metadata/column_mappings.csv",  # kbza
        f"./result/{dataset.upper()}/metadata/column_mappings.csv",
        f"./result/{dataset.lower()}/metadata/column_mappings.csv"
    ]
    
    for path in potential_paths:
        if Path(path).exists():
            try:
                df = pd.read_csv(path, dtype=str)
                print(f"[INFO] Loaded column mappings from: {path}")
                return df
            except Exception as e:
                print(f"[WARN] Failed to load column mappings from {path}: {e}")
                continue
    
    print(f"[WARN] No column mappings found for dataset '{dataset}'. Using fallback behavior.")
    return None


def build_column_translation_maps(colmap_df: pd.DataFrame) -> tuple:
    """
    Build translation dictionaries from column mappings CSV.
    Returns (node_to_df, df_to_node) dictionaries for bidirectional translation.
    """
    if colmap_df is None:
        return {}, {}
    
    node_to_df = {}
    df_to_node = {}
    
    # Find the update column (case insensitive)
    update_col = None
    for col in colmap_df.columns:
        if 'update' in col.lower():
            update_col = col
            break
    
    if update_col is None:
        print("[WARN] No 'Column_Name_Update' column found in mappings CSV")
        return {}, {}
    
    # Build translation maps
    for _, row in colmap_df.iterrows():
        original = row.get('Column_Name', '')
        updated = row.get(update_col, '')
        
        if pd.notna(original) and pd.notna(updated) and original and updated:
            # Map both directions
            node_to_df[updated] = original  # Graph node -> DataFrame column
            df_to_node[original] = updated  # DataFrame column -> Graph node
            
    print(f"[INFO] Built column translation maps: {len(node_to_df)} mappings")
    return node_to_df, df_to_node


def translate_columns_if_available(cols, available_columns, node_to_df_map):
    """
    Translate column names using mapping if available, fallback to original names.
    Preserves backward compatibility by always returning valid column list.
    """
    if not node_to_df_map:
        return cols  # No translation available, use original
    
    translated = []
    for col in cols:
        # Try translation first
        if col in node_to_df_map and node_to_df_map[col] in available_columns:
            translated.append(node_to_df_map[col])
        # Fallback to original if available
        elif col in available_columns:
            translated.append(col)
        # Last resort: include original (may cause KeyError, but preserves original behavior)
        else:
            translated.append(col)
    
    return translated


def main() -> None:
    parser = argparse.ArgumentParser("Counterfactual Student Workflow (catalog | forward | inverse | pretrain)")
    # Common
    parser.add_argument("--mode", type=str, required=True, choices=["catalog", "forward", "inverse", "pretrain"],
                        help="catalog: static dictionary; forward: set targets; inverse: pick parent for a target.")
    parser.add_argument("--student_id", type=str, default="100004")
    parser.add_argument("--dataset", type=str, default="kbza", choices=["kbza", "cusp"])
    parser.add_argument("--iteration", type=str, default="8th_iteration")
    parser.add_argument("--categories", type=str, nargs="+", default=None,
                        choices=["Academics", "SEWellbeing", "Health"], help="Optional: limit to subset of categories.")
    parser.add_argument("--save_dir", type=Path, default=None)
    # Forward mode inputs
    parser.add_argument("--targets", type=str, default=None,
                        help="Format: 'Academics:NodeA=85,NodeB=90;SEWellbeing:NodeC=7'; if missing, interactive input follows.")
    parser.add_argument("--parent", type=str, default=None,
                        help="Inverse mode: chosen parent to intervene. If missing, interactive.")
    # Optional: immutable parents to exclude from intervention
    parser.add_argument("--immutable", type=str, default="Gender,Student_ID")
    args = parser.parse_args()

    # === Step 1: Load data and causal graph path ===
    # Purpose: Prepare the cohort data and pre-computed causal graph for later analysis.
    # Input: dataset name (args.dataset), iteration (args.iteration), student_id (args.student_id)
    # Output: cohort_df containing student performance data; dot_path to the corresponding causal graph.
    latest_grade, class_csv, _, _ = prepare_paths(args.iteration, args.student_id)
    df, _, _, _, _ = load_kbza(args.dataset, latest_grade, class_csv, module="module3")
    student_row = df[df["Student_ID"] == int(args.student_id)]

    stuid_list = []
    json_path = Path(f"dataset/{args.iteration}/kbza/json/student_to_grade_history.json")
 
    # 读取 JSON 文件
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 收集所有年级（去重）
    all_grades = set()
    for grades in data.values():
        all_grades.update(grades)
    
    stuid_list = list(all_grades)

    out_dir = args.save_dir or Path(f"./result/{args.dataset}/future_path_simulator")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) --- 补丁1: if student_id not found, write error JSON --- 
    if student_row.empty:
        payload = {
            "student_meta": {
                "student_id": args.student_id,
                "dataset": args.dataset,
                "iteration": args.iteration,
            },
            "mode": args.mode,
            "errors": [f"student_not_found: Student_ID={args.student_id} not found."],
        }
        fp = out_dir / f"{args.student_id}__error__{args.mode}.json"
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
        print(f"[ERR] Student not found. Saved error JSON: {fp}")
        return

    observed = student_row.iloc[0:1].reset_index(drop=True)
    # dob = observed['DOB']
    observed_wnan = observed
    observed = observed.dropna(axis=1, how="any")
    dot_path = locate_graph(args.dataset, latest_grade)
    causal_matrix, node_names = prepare_causal_matrix(dot_path)
    cycle = grade_to_cycle(latest_grade)
    # variable_names = observed.columns.tolist()
    
    # Student meta
    def safe(col, default=""):
        return str(observed[col].values[0]) if col in observed.columns else default
    OUT_LABEL = {"Academics": "Academics", "SEWellbeing": "S, E & Wellbeing", "Health": "Health"}
    DISPLAY2INTERNAL = {v: k for k, v in OUT_LABEL.items()}
    FEATURE_SUMMARY_XLSX = Path("./result/kbza/metadata/feature_summary.xlsx")
    COLUMN_MAPPING_CSV = Path("./result/kbza/metadata/column_mappings.csv")
    student_meta = {
        "student_id": args.student_id,
        "dataset": args.dataset,
        "iteration": args.iteration,
        "name": safe("name", args.student_id),
        "surname": safe("surname", args.student_id),
        "dob": safe("dob", args.student_id),
        "cycle": safe("cycle", cycle),
        "grade": safe("grade", str(latest_grade)),
    }

    # === Build catalog (static) ===
    catalog, AVAILABLE_NODES_BY_CAT, node2subject, node2range = build_catalog(
        latest_grade=latest_grade,
        df_student=observed,
        node_names=node_names,
        feature_summary_path=FEATURE_SUMMARY_XLSX,
        colmap_path=COLUMN_MAPPING_CSV,
        out_label=OUT_LABEL,
    )

    # Selected categories
    if not args.categories:
        sel_cats = list(OUT_LABEL.keys())
    else:
        sel_cats = [DISPLAY2INTERNAL.get(c, c) for c in args.categories]
    sel_disp = [OUT_LABEL[c] for c in sel_cats]  # ['Academics', 'S, E & Wellbeing', 'Health']
    catalog = {k: v for k, v in catalog.items() if k in sel_disp}

    # --- build node -> ymax mapping once (case-insensitive) ---
    colmap_df = pd.read_csv(COLUMN_MAPPING_CSV, dtype=str)  # if you already have `colmap`, reuse it
    ymax_col = next((c for c in colmap_df.columns if str(c).lower() == "ymax"), None)
    NODE_YMAX = {}
    if ymax_col is not None and "Column_Name_Update" in colmap_df.columns:
        for _, r in colmap_df.iterrows():
            key = str(r["Column_Name_Update"])
            val = r.get(ymax_col, None)
            if pd.notna(val):
                try:
                    NODE_YMAX[key] = float(val)
                except Exception:
                    pass

    # === Mode: PRETRAIN ===
    if args.mode == "pretrain":
        return_msg(
                    types="pretrain",
                    full_data=df,
                    latest_grade=latest_grade,
                    variables_names=node_names,
                    causal_matrix=causal_matrix,
                    observed_data=observed_wnan,
                    treatment_name=None,
                    outcome_name=None,
                    target_value=None,
                    # stuid=args.student_id,
                    stuid=latest_grade,
                    stu_list=stuid_list,
                )
        pass


    # === Mode: CATALOG ===
    if args.mode == "catalog":
        # Purpose: Emit static JSON only once; no targets needed.
        # Output file: {student_id}_catalog.json
        payload = {
            "student_meta": student_meta,
            "catalog": catalog
        }
        p = out_dir / f"{args.student_id}_catalog.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
        print(f"[OK] Saved catalog: {p}")
        return

    # Helper: neighbors
    def neighbors(node: str):
        return (
            get_neighbors(causal_matrix, node_names, "children", node),
            get_neighbors(causal_matrix, node_names, "parents", node),
        )

    # === Mode: FORWARD ===
    if args.mode == "forward":
        # Purpose: Let user select up to 3 targets and set integer values; output one forward JSON per target.
        # Input: --targets or interactive; ranges used to clip integer values.
        # Output file(s): {student_id}__{node}__{value}__forward.json
        raw = parse_targets_arg(args.targets)

        import re, hashlib

        def _slugify_token(s: str, max_len: int = 32) -> str:
            """ASCII-only slug: spaces/非字母数字 -> '-', 连续合并，小写；过长截断并加短哈希。"""
            raw = re.sub(r'[^A-Za-z0-9]+', '-', s).strip('-').lower() or 'na'
            if len(raw) <= max_len:
                return raw
            h = hashlib.sha1(s.encode('utf-8')).hexdigest()[:8]
            return raw[:max_len] + '-' + h

        def build_targets_slug(aggregated_results, max_total_len: int = 96) -> str:
            """
            aggregated_results: list of payloads, each has keys 'target' and 'value'
            生成类似 "english-85__mathematics-90" 的短标签；过长时附短哈希。
            """
            pairs = []
            for r in aggregated_results:
                node = str(r.get("target", "na"))
                # value 用整型展示，更稳定
                val  = int(round(float(r.get("value", 0))))
                pairs.append((node, val))
            # 按节点名排序，保证顺序稳定
            pairs.sort(key=lambda x: x[0].lower())
            parts = [f"{_slugify_token(n)}-{v}" for n, v in pairs]
            slug_src = "__".join(parts)
            if len(slug_src) <= max_total_len:
                return slug_src
            # 太长则压缩并加整体哈希，避免冲突
            h = hashlib.sha1(slug_src.encode('utf-8')).hexdigest()[:8]
            return "__".join(parts)[:max_total_len] + "__" + h

        def nodes_with_values(names, observed_df, node2range_map):
            """
            Convert a list of node names into [{"name", "current", "SetMin", "SetMax"}].
            - observed_df: a single-row DataFrame for the current student (your `observed`)
            - node2range_map: dict node -> (SetMin, SetMax)
            """
            out = []
            for n in names or []:
                # current value (robust to missing / NaN)
                cur = None
                if n in observed_df.columns:
                    try:
                        v = observed_df[n].values[0]
                        if not pd.isna(v):
                            cur = float(v)
                    except Exception:
                        cur = None
                # allowed range
                SetMin, SetMax = node2range_map.get(n, (None, None))
                out.append({
                    "name": n,
                    "current": cur,
                    "SetMin": SetMin,
                    "SetMax": SetMax
                })
            return out

        # Interactive fallback if not provided
        if not raw:
            print("No --targets provided. Interactive target input (up to 3).")
            # Show available nodes for selected categories
            for icat in sel_cats:
                disp = OUT_LABEL[icat]
                nodes = AVAILABLE_NODES_BY_CAT.get(icat, [])
                if not nodes:
                    continue
                print(f"\n[{disp}] available nodes (choose by exact name):")
                for n in nodes[:50]:  # print a subset to avoid flooding
                    SetMin, SetMax = node2range.get(n, (None, None))
                    cur = float(observed[n].values[0]) if n in observed.columns else None
                    print(f"  - {n} (current={cur}, range=[{SetMin},{SetMax}])")
            raw = {}
            cnt = 0
            while cnt < 3:
                cat_in = input("\nEnter category (Academics/SEWellbeing/Health or blank to stop): ").strip()
                if not cat_in:
                    break
                icat = DISPLAY2INTERNAL.get(cat_in, cat_in)
                if icat not in sel_cats:
                    print("  Invalid or unselected category. Try again.")
                    continue
                node_in = input("Enter node name: ").strip()
                if node_in not in set(AVAILABLE_NODES_BY_CAT.get(icat, [])):
                    print("  Node not available in this category. Try again.")
                    continue
                try:
                    val_in = float(input("Enter integer target value: ").strip())
                except Exception:
                    print("  Invalid value. Try again.")
                    continue
                raw.setdefault(icat, {})[node_in] = val_in
                cnt += 1


        # 补丁2: --- 检查 raw 中非法的类别/节点，并为这些目标各自产出一个错误 JSON ---
        invalid_targets = []  # (reason, icat, node, val)
        for icat, d in (raw or {}).items():
            if icat not in sel_cats:
                for node, val in d.items():
                    invalid_targets.append(("invalid_category", icat, node, val))
                continue
            valid_nodes = set(AVAILABLE_NODES_BY_CAT.get(icat, []))
            for node, val in d.items():
                if node not in valid_nodes:
                    invalid_targets.append(("invalid_node", icat, node, val))

        for reason, icat_bad, node_bad, val_bad in invalid_targets:
            disp_cat_bad = OUT_LABEL.get(icat_bad, icat_bad)
            payload_err = {
                "student_id": args.student_id,
                "target": node_bad,
                "value": val_bad,
                "category": disp_cat_bad,
                "errors": [f"{reason}: node='{node_bad}' not available under category='{disp_cat_bad}'"],
            }
            fp_err = out_dir / f"{args.student_id}__{node_bad}__error__forward.json"
            with open(fp_err, "w", encoding="utf-8") as f:
                json.dump(payload_err, f, indent=4, ensure_ascii=False)
            print(f"[WARN] Saved invalid target JSON: {fp_err}")

        # Filter to selected categories and enforce <=3
        filtered: Dict[str, Dict[str, float]] = {}
        for icat, d in raw.items():
            if icat not in sel_cats:
                continue
            valid_nodes = set(AVAILABLE_NODES_BY_CAT.get(icat, []))
            for node, val in d.items():
                if node in valid_nodes:
                    filtered.setdefault(icat, {})[node] = val
        filtered, warns = enforce_max(filtered, limit=3)
        for w in warns:
            print(f"[WARN] {w}")


        # ---- Aggregate per-target payloads, then write ONE JSON file ----
        aggregated_results = []
        global_errors = []  # collect all local_errors to put into the aggregated JSON

        # Emit one JSON per target
        for icat, d in filtered.items():
            disp_cat = OUT_LABEL[icat]
            for node, v in d.items():
                # 补丁3: --- 检查目标值是否在范围内 ---
                local_errors = []  # 👈 针对当前 target 的错误
                SetMin, SetMax = node2range.get(node, (None, None))
                raw_int = int(round(v))
                if ((SetMin is not None and not pd.isna(SetMin) and raw_int < SetMin) or
                    (SetMax is not None and not pd.isna(SetMax) and raw_int > SetMax)):
                    _add_error(local_errors, "target_value_out_of_range", None,
                            input_value=raw_int, SetMin=SetMin, SetMax=SetMax)
                tgt = clip_int_to_range(raw_int, (SetMin, SetMax))  # 仍然按范围裁剪，保证可用
                try:
                    cur_val = float(observed[node].values[0]) if node in observed.columns else None
                except Exception as e:
                    cur_val = None
                    _add_error(local_errors, "read_current_value_failed", e)

                children, parents_all = neighbors(node)
                children_info = nodes_with_values(children, observed, node2range)
                parents_info  = nodes_with_values(parents_all, observed, node2range)
                
                full_scale = NODE_YMAX.get(
                    node,
                    SetMax if (SetMax is not None and not pd.isna(SetMax)) else 100.0
                )
                # Forward effects via your generator
                fwd = return_msg(
                    types="forward",
                    full_data=df,
                    latest_grade=latest_grade,
                    variables_names=node_names,
                    causal_matrix=causal_matrix,
                    observed_data=observed_wnan,
                    treatment_name=None,
                    outcome_name=node,
                    target_value=tgt,
                    # stuid=args.student_id,
                    stuid=latest_grade,
                    stu_list=stuid_list
                )
                succ, thr = [], []
                if isinstance(fwd, dict):
                    for _, sent in fwd.items():
                        parts = str(sent).split(":", 1)
                        if len(parts) == 2:
                            k, b = parts[0].strip().lower(), parts[1].strip()
                            if k.startswith("success"):
                                succ.append(b)
                            elif k.startswith("potential"):
                                thr.append(b)
                            else:
                                succ.append(str(sent))
                        else:
                            succ.append(str(sent))
                else:
                    succ.append(str(fwd))

                payload = {
                    # Keys required by you for forward result
                    "target": node,
                    "value": tgt,
                    # Rich context (per your legacy structure)
                    "category": disp_cat,
                    "current grade": {"current_grade": cur_val, "full_grade": full_scale},
                    "target grade": {"target_grade": tgt, "full_grade": full_scale},
                    "allowable_range": {"SetMin": SetMin, "SetMax": SetMax},
                    "direct_children": children_info,
                    "direct_parents": parents_info,
                    "(forward) simulated_success_threats": {
                        "success scenario": succ,
                        "potential threats": thr
                    }
                }

                if local_errors:
                    payload["errors"] = local_errors
                    
                aggregated_results.append(payload)
        
        # 若没有合法 target，直接返回（或抛错）
        if not aggregated_results:
            print("[WARN] No valid targets to export for forward mode.")
            return

        # 写入单一聚合 JSON：文件名体现 targets
        out_payload = {
            "student_meta": student_meta,
            "mode": "forward",
            "results": aggregated_results
        }
        if global_errors:
            out_payload["warnings"] = global_errors

        targets_slug = build_targets_slug(aggregated_results)
        fp_agg = out_dir / f"{args.student_id}__forward__{targets_slug}.json"

        with open(fp_agg, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=4, ensure_ascii=False)
        print(f"[OK] Saved aggregated forward: {fp_agg}")

        return

    # === Mode: INVERSE ===
    # 先收集所有 targets 的父节点并集（去 IMMUTABLE），再以“父节点”为外层循环统一评估。
    if args.mode == "inverse":
        IMMUTABLE = {x.strip() for x in (args.immutable or '').split(",") if x.strip()}
        local_errors = []

        # -------- helpers --------
        def nodes_with_values(names, observed_df, node2range_map):
            """
            Convert list of node names into [{"name","current","SetMin","SetMax"}].
            """
            out = []
            for n in names or []:
                cur = None
                if n in observed_df.columns:
                    try:
                        v = observed_df[n].values[0]
                        if not pd.isna(v):
                            cur = float(v)
                    except Exception:
                        cur = None
                SetMin, SetMax = node2range_map.get(n, (None, None))
                out.append({"name": n, "current": cur, "SetMin": SetMin, "SetMax": SetMax})
            return out

        import re, hashlib

        def _slugify_token(s: str, max_len: int = 32) -> str:
            raw = re.sub(r'[^A-Za-z0-9]+', '-', str(s)).strip('-').lower() or 'na'
            if len(raw) <= max_len:
                return raw
            h = hashlib.sha1(str(s).encode('utf-8')).hexdigest()[:8]
            return raw[:max_len] + '-' + h

        def build_targets_slug(pairs, max_total_len: int = 96) -> str:
            """
            pairs: list of (node, value_int). Produce 'english-85__mathematics-90' like slug.
            """
            pairs = [(str(n), int(round(float(v)))) for (n, v) in pairs]
            pairs.sort(key=lambda x: x[0].lower())
            parts = [f"{_slugify_token(n)}-{v}" for n, v in pairs]
            slug_src = "__".join(parts)
            if len(slug_src) <= max_total_len:
                return slug_src
            h = hashlib.sha1(slug_src.encode('utf-8')).hexdigest()[:8]
            return slug_src[:max_total_len] + "__" + h

        def build_inverse_slug(parent_name: str, targets_pairs):
            """
            Filename slug for inverse: include eligible targets only, parent added separately.
            """
            tslug = build_targets_slug(targets_pairs) if targets_pairs else "no-eligible-targets"
            return tslug

        def parse_targets_str(s: str):
            """
            Parse --targets string like:
            'Academics:NodeA=85,NodeB=90;SEWellbeing:NodeC=7'
            Return: list[dict] with keys {icat, node, val}
            """
            out = []
            if not s:
                return out
            for part in s.split(";"):
                part = part.strip()
                if not part:
                    continue
                if ":" in part:
                    cat_raw, nodes_part = part.split(":", 1)
                    icat = DISPLAY2INTERNAL.get(cat_raw.strip(), cat_raw.strip())
                else:
                    icat, nodes_part = None, part

                for nv in nodes_part.split(","):
                    nv = nv.strip()
                    if not nv:
                        continue
                    if "=" not in nv:
                        _add_error(local_errors, "targets_parse_error", None, piece=nv)
                        continue
                    n, v = nv.split("=", 1)
                    n = n.strip()
                    try:
                        val = float(v.strip())
                    except Exception as e:
                        _add_error(local_errors, "targets_value_not_float", e, node=n, raw=v.strip())
                        continue
                    # infer category if not given
                    icat_final = icat
                    if icat_final is None:
                        for _icat, nodes in AVAILABLE_NODES_BY_CAT.items():
                            if n in nodes:
                                icat_final = _icat
                                break
                    if icat_final is None:
                        _add_error(local_errors, "node_category_not_found", None, node=n)
                        continue
                    if 'sel_cats' in locals() and icat_final not in sel_cats:
                        _add_error(local_errors, "node_not_in_selected_categories", None, node=n, icat=icat_final)
                        continue
                    out.append({"icat": icat_final, "node": n, "val": val})
            return out

        # -------- collect targets (CLI or interactive) --------
        targets_items = parse_targets_str(args.targets)

        if not targets_items:
            print("Inverse mode: no --targets provided; entering interactive.")
            while True:
                cat_in = input("\nEnter category (Academics/SEWellbeing/Health or blank to finish): ").strip()
                if not cat_in:
                    break
                icat = DISPLAY2INTERNAL.get(cat_in, cat_in)
                if 'sel_cats' in locals() and icat not in sel_cats:
                    print("  Invalid or unselected category. Try again.")
                    continue

                nodes_in_cat = AVAILABLE_NODES_BY_CAT.get(icat, [])
                if not nodes_in_cat:
                    print("  No nodes in this category. Choose another.")
                    continue

                print(f"\n[{OUT_LABEL.get(icat, icat)}] available nodes:")
                for n in nodes_in_cat[:50]:
                    SetMin, SetMax = node2range.get(n, (None, None))
                    cur = float(observed[n].values[0]) if n in observed.columns else None
                    print(f"  - {n} (current={cur}, range=[{SetMin},{SetMax}])")

                node_in = input("Enter target node: ").strip()
                if node_in not in set(nodes_in_cat):
                    print("  Node not available in this category. Try again.")
                    continue
                try:
                    val_in = float(input("Enter target value (will be rounded to int): ").strip())
                except Exception:
                    print("  Invalid value. Try again.")
                    continue

                targets_items.append({"icat": icat, "node": node_in, "val": val_in})
                more = input("Add another target? (y/N): ").strip().lower()
                if more != "y":
                    break

            if not targets_items:
                raise ValueError("No targets specified for inverse mode.")

        # -------- validate & clip each target --------
        normalized_targets = []  # [{icat,node,raw_val,raw_int,tgt,SetMin,SetMax,cur_val}]
        for t in targets_items:
            node = t["node"]
            raw_val = float(t["val"])
            raw_int = int(round(raw_val))
            SetMin, SetMax = node2range.get(node, (None, None))

            if ((SetMin is not None and not pd.isna(SetMin) and raw_int < SetMin) or
                (SetMax is not None and not pd.isna(SetMax) and raw_int > SetMax)):
                _add_error(local_errors, "target_value_out_of_range", None,
                        node=node, input_value=raw_int, SetMin=SetMin, SetMax=SetMax)

            tgt = clip_int_to_range(raw_int, (SetMin, SetMax))
            cur_val = float(observed[node].values[0]) if node in observed.columns else None

            normalized_targets.append({
                "icat": t["icat"], "node": node,
                "raw_val": raw_val, "raw_int": raw_int, "tgt": tgt,
                "SetMin": SetMin, "SetMax": SetMax, "cur_val": cur_val
            })

        if not normalized_targets:
            raise ValueError("No valid targets after validation.")

        # -------- precompute parents per target --------
        per_target_parents = {}      # node -> list of all parents
        per_target_children = {}     # node -> list of children
        no_parent_targets = []       # nodes with no parents
        for t in normalized_targets:
            node = t["node"]
            parents_all = get_neighbors(causal_matrix, node_names, "parents", node)
            children_all = get_neighbors(causal_matrix, node_names, "children", node)
            per_target_parents[node] = parents_all
            per_target_children[node] = children_all
            if not parents_all:
                no_parent_targets.append(node)

        # -------- build union of parents across targets that HAVE parents; filter IMMUTABLE --------
        parents_union = set()
        for node, p_all in per_target_parents.items():
            if p_all:  # only accumulate if this target has parents
                parents_union.update(p_all)
        modifiable_union = [p for p in sorted(parents_union) if p not in IMMUTABLE]

        # choose/validate parent
        parent = args.parent
        if parent:
            if parent not in parents_union:
                _add_error(local_errors, "parent_not_in_union_of_targets", None, parent=parent)
            if parent in IMMUTABLE:
                _add_error(local_errors, "parent_is_immutable", None, parent=parent)
            if local_errors:
                # if illegal, reset and fall back to interactive
                parent = None

        if not parent:
            print("\nAvailable parents for intervention (union across eligible targets, modifiable only):")
            if not modifiable_union:
                # nothing to choose and likely no eligible targets anyway
                raise ValueError("No modifiable parents available for the selected targets (targets may all be root nodes).")
            for i, p in enumerate(modifiable_union, 1):
                print(f"  {i}. {p}")
            try:
                idx = int(input("Choose parent index: ").strip())
                if not (1 <= idx <= len(modifiable_union)):
                    raise ValueError
                parent = modifiable_union[idx - 1]
            except Exception:
                raise ValueError("Invalid parent selection.")

        # -------- select eligible targets for the chosen parent --------
        eligible_targets = []
        skipped_no_parents = []
        skipped_parent_not_applicable = []

        for t in normalized_targets:
            node = t["node"]
            p_all = per_target_parents.get(node, [])
            if not p_all:
                skipped_no_parents.append(node)  # skip targets that have no parents at all
                continue
            if parent not in p_all:
                skipped_parent_not_applicable.append(node)  # chosen parent not applicable to this target
                continue
            eligible_targets.append(t)

        # If nothing eligible, emit an aggregated JSON with warnings and return
        if not eligible_targets:
            out_payload = {
                "student_id": args.student_id,
                "mode": "inverse",
                "selected_parent": parent,
                "results": [],
                "warnings": (
                    local_errors +
                    ([f"skipped_no_parents: {skipped_no_parents}"] if skipped_no_parents else []) +
                    ([f"skipped_parent_not_applicable: {skipped_parent_not_applicable}"] if skipped_parent_not_applicable else [])
                )
            }
            fname_slug = build_inverse_slug(parent, [])
            fp_agg = out_dir / f"{args.student_id}__inverse__{fname_slug}__parent-{_slugify_token(parent)}.json"
            with open(fp_agg, "w", encoding="utf-8") as f:
                json.dump(out_payload, f, indent=4, ensure_ascii=False)
            print(f"[OK] Saved inverse (no eligible targets): {fp_agg}")
            return

        # -------- run inverse per eligible target & aggregate --------
        aggregated_results = []
        global_errors = list(local_errors) if local_errors else []

        for t in eligible_targets:
            node = t["node"]
            tgt = t["tgt"]
            SetMin, SetMax = t["SetMin"], t["SetMax"]
            icat_of_node = t["icat"]
            cur_val = t["cur_val"]

            children = per_target_children[node]
            parents_all = per_target_parents[node]
            modifiable_here = [p for p in parents_all if p not in IMMUTABLE]

            children_info = nodes_with_values(children, observed, node2range)
            parents_info_all = nodes_with_values(parents_all, observed, node2range)
            parents_info_mod = nodes_with_values(modifiable_here, observed, node2range)

            # IMPORTANT: pass the chosen parent to the solver if API supports it
            inv = return_msg(
                types="cost",
                full_data=df,
                latest_grade=latest_grade,
                variables_names=node_names,
                causal_matrix=causal_matrix,
                observed_data=observed_wnan,
                treatment_name=parent,     # <<<<<<<<<<<<<<  use selected parent
                outcome_name=node,
                target_value=tgt,
                # stuid=args.student_id,              
                stuid=latest_grade,      
                stu_list=stuid_list
            )

            optimal_actions, lower_cost = [], None
            if isinstance(inv, (list, tuple)) and len(inv) >= 1:
                first = inv[0]
                if isinstance(first, dict):
                    optimal_actions = list(first.values())
                else:
                    optimal_actions = [str(first)]
                if len(inv) >= 2:
                    lower_cost = inv[1]
            elif isinstance(inv, dict):
                optimal_actions = list(inv.values())
            else:
                optimal_actions = [str(inv)]

            full_scale = NODE_YMAX.get(
                node,
                SetMax if (SetMax is not None and not pd.isna(SetMax)) else 100.0
            )

            per_target_payload = {
                "target": node,
                "value": tgt,
                "category": OUT_LABEL.get(icat_of_node, icat_of_node),
                "current grade": {"current_grade": cur_val, "full_grade": full_scale},
                "target grade": {"target_grade": tgt, "full_grade": full_scale},
                "allowable_range": {"SetMin": SetMin, "SetMax": SetMax},
                "direct_children": children_info,
                "direct_parents": {"all": parents_info_all, "modifiable": parents_info_mod},
                "(inverse) actions_to_be_taken": {
                    "parent": parent,
                    "optimal actions": optimal_actions,
                    "lower cost": lower_cost
                },
                "source_column": parent
            }

            aggregated_results.append(per_target_payload)

        # -------- union info blocks for meta section --------
        parents_union_info = nodes_with_values(sorted(parents_union), observed, node2range)
        modifiable_union_info = nodes_with_values([p for p in sorted(parents_union) if p not in IMMUTABLE], observed, node2range)

        # -------- write ONE aggregated JSON (filename contains parent + eligible targets) --------
        # targets_pairs_for_slug = [(r["target"], r["value"]) for r in aggregated_results]
        targets_pairs_for_slug = [(t["node"], t["tgt"]) for t in normalized_targets]
        fname_slug = build_inverse_slug(parent, targets_pairs_for_slug)

        out_payload = {
            "student_id": args.student_id,
            "mode": "inverse",
            "selected_parent": parent,
            "parents_union": parents_union_info,
            "modifiable_union": modifiable_union_info,
            "results": aggregated_results
        }
        if local_errors or skipped_no_parents or skipped_parent_not_applicable:
            out_payload["warnings"] = []
            out_payload["warnings"].extend(local_errors)
            if skipped_no_parents:
                out_payload["warnings"].append({"skipped_no_parents": skipped_no_parents})
            if skipped_parent_not_applicable:
                out_payload["warnings"].append({"skipped_parent_not_applicable": skipped_parent_not_applicable})
                
        fp_agg = out_dir / f"{args.student_id}__inverse__{fname_slug}__parent-{_slugify_token(parent)}.json"
        with open(fp_agg, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=4, ensure_ascii=False)
        print(f"[OK] Saved aggregated inverse: {fp_agg}")

        return


if __name__ == "__main__":
    main()
