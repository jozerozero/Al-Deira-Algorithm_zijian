"""
Stateful FastAPI service for Counterfactual Student Outcome Analysis
-------------------------------------------------------------------
This refactor keeps heavy assets (dataframes, graphs, causal matrices, column
mappings) in memory across requests so you don't reload them each time.

Key ideas
- Load once on startup (FastAPI lifespan): metadata, mappings, caches, threadpool.
- Per request: parse payload -> call service methods that re-use cached assets.
- Caching layers for: grade lookup, causal matrices per (dataset, grade),
  dataframes per (dataset, iteration, grade), and per-student row slices.
- File outputs preserved (optional). You can also return in-memory JSON only.
- Safe for concurrent requests via thread locks around cache mutation.

Run:
  uvicorn app_stateful:app --host 0.0.0.0 --port 8000 --workers 1

NOTE: Use workers=1 if you rely on Python process memory for state. If you need
horizontal scaling, plug a shared cache (Redis) for cross-process sharing.
"""
from __future__ import annotations
import os, json, re, hashlib, traceback, threading
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import math
import pandas as pd
import numpy as np


from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor
import asyncio

import pandas as pd
pd.set_option("future.no_silent_downcasting", True)

# --- Project root & imports (use your existing modules) ---
PROJECT_ROOT = Path(__file__).resolve().parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.module1_causal_graph.m1_utils.utils_main import prepare_paths, load_kbza, grade_to_cycle
from modules.module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from modules.module3_counterfactual_machine.m3_utils.utils_main import (
    prepare_causal_matrix, _add_error, parse_targets_arg, enforce_max,
    build_catalog, get_neighbors, clip_int_to_range, get_ancestors
)
from modules.module3_counterfactual_machine.counterfactual_lib.counterfactual_model import return_msg

# ==============================
# Pydantic schemas
# ==============================
class RunPayload(BaseModel):
    mode: str = Field(..., pattern=r"^(catalog|forward|inverse|pretrain)$")
    student_id: str = "100004"
    dataset: str = Field("kbza", pattern=r"^(kbza|cusp)$")
    iteration: str = "8th_iteration"
    categories: Optional[List[str]] = Field(None, description="Academics/SEWellbeing/Health")
    targets: Optional[str] = Field(None, description="'Academics:NodeA=85,NodeB=90;SEWellbeing:NodeC=7'")
    parent: Optional[str] = None
    child: Optional[str] = None
    immutable: str = "Gender,Student_ID"
    save_dir: Optional[str] = None
    write_files: bool = True  # control writing JSON files to disk

# ==============================
# Utilities (slugs, translation, node info)
# ==============================
_slug_re = re.compile(r"[^A-Za-z0-9]+")

def _slugify_token(s: str, max_len: int = 32) -> str:
    raw = _slug_re.sub("-", str(s)).strip("-").lower() or "na"
    if len(raw) <= max_len:
        return raw
    h = hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:8]
    return raw[:max_len] + "-" + h


def build_targets_slug(pairs: List[Tuple[str, float]], max_total_len: int = 96) -> str:
    pairs = [(str(n), int(round(float(v)))) for (n, v) in pairs]
    pairs.sort(key=lambda x: x[0].lower())
    parts = [f"{_slugify_token(n)}-{v}" for n, v in pairs]
    slug_src = "__".join(parts)
    if len(slug_src) <= max_total_len:
        return slug_src
    h = hashlib.sha1(slug_src.encode("utf-8")).hexdigest()[:8]
    return slug_src[:max_total_len] + "__" + h


def nodes_with_values(names, observed_df, node2range_map):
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

# ==============================
# Stateful service object
# ==============================
# zijian
csv_path = Path("./result/kbza/metadata/column_mappings.csv")
df = pd.read_csv(csv_path)

    # 构造字典：key 是 Feature_in_Dot，value 是 Feature_in_Short
mapping_dict = dict(zip(df["Feature_in_Dot"], df["Feature_in_Short"]))

class CausalService:
    def __init__(self):
        self.lock = threading.RLock()
        self.exec_pool = ThreadPoolExecutor(max_workers=os.cpu_count())
        self.io_pool = ThreadPoolExecutor(max_workers=8)

        # Global constants
        self.OUT_LABEL = {"Academics": "Academics", "SEWellbeing": "S, E & Wellbeing", "Health": "Health"}
        self.DISPLAY2INTERNAL = {v: k for k, v in self.OUT_LABEL.items()}
        self.FEATURE_SUMMARY_XLSX = Path("./result/kbza/metadata/feature_summary.xlsx")
        self.COLUMN_MAPPING_CSV = Path("./result/kbza/metadata/column_mappings.csv")
        self.student_grade_map_path = Path("dataset")  # base to locate iteration json

        # Caches
        self.colmap_df: Optional[pd.DataFrame] = None
        self.ymax_map: Dict[str, float] = {}
        self.student_to_grade_history: Dict[str, List[str]] = {}

        # Keyed caches
        self.df_cache: Dict[Tuple[str, str, int], pd.DataFrame] = {}
        self.causal_cache: Dict[Tuple[str, int], Tuple[pd.DataFrame, List[str]]] = {}
        self.dot_cache: Dict[Tuple[str, int], Path] = {}
        self.student_row_cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}

        # Build once
        self._load_column_mappings()

    # ---------- Startup helpers ----------
    def _load_column_mappings(self):
        if self.COLUMN_MAPPING_CSV.exists():
            try:
                self.colmap_df = pd.read_csv(self.COLUMN_MAPPING_CSV, dtype=str)
                ymax_col = next((c for c in self.colmap_df.columns if str(c).lower() == "ymax"), None)
                if ymax_col is not None and "Column_Name_Update" in self.colmap_df.columns:
                    for _, r in self.colmap_df.iterrows():
                        key = str(r["Column_Name_Update"]) if pd.notna(r.get("Column_Name_Update")) else None
                        val = r.get(ymax_col, None)
                        if key and pd.notna(val):
                            try:
                                self.ymax_map[key] = float(val)
                            except Exception:
                                pass
            except Exception as e:
                print(f"[WARN] Failed to load column mappings: {e}")
        else:
            print("[WARN] COLUMN_MAPPING_CSV not found; continuing without ymax map.")

    def _load_student_history(self, iteration: str) -> Dict[str, List[str]]:
        key = iteration
        if key in self.student_to_grade_history:
            return self.student_to_grade_history
        path = Path(f"dataset/{iteration}/kbza/json/student_to_grade_history.json")
        if not path.exists():
            print(f"[WARN] {path} not found; using empty history.")
            self.student_to_grade_history = {}
            return self.student_to_grade_history
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.student_to_grade_history = data
        except Exception as e:
            print(f"[WARN] Failed reading {path}: {e}")
            self.student_to_grade_history = {}
        return self.student_to_grade_history

    # ---------- Core loaders with caching ----------
    def _prepare_df_for(self, dataset: str, iteration: str, student_id: str) -> Tuple[pd.DataFrame, int, str, str]:
        """Return (df, latest_grade, class_csv, cycle) for the student's cohort, caching by (dataset, iteration, grade)."""
        latest_grade, class_csv, _, _ = prepare_paths(iteration, student_id)
        cache_key = (dataset, iteration, latest_grade)
        if cache_key not in self.df_cache:
            df, _, _, _, _ = load_kbza(dataset, latest_grade, class_csv, module="module3")
            self.df_cache[cache_key] = df
        df = self.df_cache[cache_key]
        cycle = grade_to_cycle(latest_grade)
        return df, latest_grade, class_csv, cycle

    def _prepare_graph_for(self, dataset: str, grade: int) -> Tuple[pd.DataFrame, List[str]]:
        ckey = (dataset, grade)
        if ckey in self.causal_cache:
            return self.causal_cache[ckey]
        dot_path = self.dot_cache.get(ckey)
        if dot_path is None:
            dot_path = locate_graph(dataset, grade)
            self.dot_cache[ckey] = dot_path
        causal_matrix, node_names = prepare_causal_matrix(dot_path)
        self.causal_cache[ckey] = (causal_matrix, node_names)
        return causal_matrix, node_names

    def _get_student_row(self, df: pd.DataFrame, student_id: str, key: Tuple[str,str,str]) -> pd.DataFrame:
        if key in self.student_row_cache:
            return self.student_row_cache[key]
        row = df[df["Student_ID"] == int(student_id)].iloc[0:1].reset_index(drop=True)
        self.student_row_cache[key] = row
        return row

    # ---------- Public API ----------
    def run(self, p: RunPayload) -> Dict[str, Any]:
        try:
            with self.lock:  # protect caches
                df, latest_grade, class_csv, cycle = self._prepare_df_for(p.dataset, p.iteration, p.student_id)
                causal_matrix, node_names = self._prepare_graph_for(p.dataset, latest_grade)
                row_key = (p.dataset, p.iteration, p.student_id)
                observed = self._get_student_row(df, p.student_id, row_key)
        except Exception:
            traceback.print_exc()
            raise HTTPException(status_code=404, detail=f"Student_ID={p.student_id} not found or data load error.")

        if observed.empty:
            return {
                "student_meta": {"student_id": p.student_id, "dataset": p.dataset, "iteration": p.iteration},
                "mode": p.mode,
                "errors": [f"student_not_found: Student_ID={p.student_id} not found."],
            }
        
        observed_wnan = observed  # keep as-is for solvers
        student_meta = {
            "student_id": p.student_id,
            "dataset": p.dataset,
            "iteration": p.iteration,
            "name": str(observed["name"].values[0]) if "name" in observed.columns else p.student_id,
            "surname": str(observed["surname"].values[0]) if "surname" in observed.columns else p.student_id,
            "dob": str(observed["dob"].values[0]) if "dob" in observed.columns else p.student_id,
            "cycle": str(observed["cycle"].values[0]) if "cycle" in observed.columns else cycle,
            "grade": str(observed["grade"].values[0]) if "grade" in observed.columns else str(latest_grade),
        }

        # catalog prerequisites
        colmap_path = self.COLUMN_MAPPING_CSV
        feature_summary_path = self.FEATURE_SUMMARY_XLSX
        catalog, AVAILABLE_NODES_BY_CAT, node2subject, node2range = build_catalog(
            latest_grade=latest_grade,
            df_student=observed,
            node_names=node_names,
            feature_summary_path=feature_summary_path,
            colmap_path=colmap_path,
            out_label=self.OUT_LABEL,
        )

        # print(p.mode)
        # exit()
        # category selection
        if p.categories and p.mode!="catalog":
            sel_cats = [self.DISPLAY2INTERNAL.get(c, c) for c in p.categories]
        else:
            sel_cats = list(self.OUT_LABEL.keys())
        sel_disp = [self.OUT_LABEL[c] for c in sel_cats]

        catalog = {k: v for k, v in catalog.items() if k in sel_disp}

        # print(catalog)
        # print("===========")
        # sel_cats = [self.DISPLAY2INTERNAL.get(c, c) for c in p.categories]
        # print(sel_cats)
        # print("===========")
        # print(list(self.OUT_LABEL.keys()))
        # print("===========")
        # print(p.categories)
        # exit()

        # helper closures
        def neighbors(node: str):
            return (
                get_neighbors(causal_matrix, node_names, "children", node),
                get_neighbors(causal_matrix, node_names, "parents", node),
            )

        # list of all grades (from history JSON)
        stuid_list: List[str] = []
        hist = self._load_student_history(p.iteration)
        all_grades = set()
        for grades in hist.values():
            all_grades.update(grades)
        stuid_list = list(all_grades)

        # output folder
        out_dir = Path(p.save_dir or f"./result/{p.dataset}/future_path_simulator")
        if p.write_files:
            out_dir.mkdir(parents=True, exist_ok=True)

        # PRETRAIN
        if p.mode == "pretrain":
            _ = return_msg(
                types="pretrain",
                latest_grade=latest_grade,
                full_data=df,
                variables_names=node_names,
                causal_matrix=causal_matrix,
                observed_data=observed_wnan,
                treatment_name=None,
                outcome_name=None,
                target_value=None,
                stuid=latest_grade,
                stu_list=stuid_list,
            )
            return {"ok": True, "mode": "pretrain"}

        # CATALOG
        if p.mode == "catalog":
            sel_cats = list(self.OUT_LABEL.keys())
            sel_disp = [self.OUT_LABEL[c] for c in sel_cats]
            catalog = {k: v for k, v in catalog.items() if k in sel_disp}
            
            # for k, v in catalog.items():
            #     for vi in v:
            #         if vi["node"] in mapping_dict.keys():
            #             vi["node"] = mapping_dict[vi["node"]]
            
            payload = {"student_meta": student_meta, "catalog": catalog}
            if p.write_files:
                fp = out_dir / f"{p.student_id}_catalog.json"
                with open(fp, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=4, ensure_ascii=False)
                payload["file_path"] = str(fp)
            return payload

        # FORWARD
        if p.mode == "forward":
            raw = parse_targets_arg(p.targets)
            # 
            # spec_child = getattr(p, "child", None)
            spec_child = p.child
            print(spec_child)

            invalid_targets = []
            for icat, d in (raw or {}).items():
                if icat not in sel_cats:
                    for node, val in d.items():
                        invalid_targets.append(("invalid_category", icat, node, val))
                    continue
                valid_nodes = set(AVAILABLE_NODES_BY_CAT.get(icat, []))
                for node, val in d.items():
                    if node not in valid_nodes:
                        invalid_targets.append(("invalid_node", icat, node, val))

            write_futs = [] 
            if p.write_files:
                for reason, icat_bad, node_bad, val_bad in invalid_targets:
                    disp_cat_bad = self.OUT_LABEL.get(icat_bad, icat_bad)
                    payload_err = {
                        "student_id": p.student_id,
                        "target": node_bad,
                        "value": val_bad,
                        "category": disp_cat_bad,
                        "errors": [f"{reason}: node='{node_bad}' not available under category='{disp_cat_bad}'"],
                    }
                    fp_err = out_dir / f"{p.student_id}__{node_bad}__error__forward.json"
                    write_futs.append(self.submit_write_json(fp_err, payload_err))
                    
            # if write_futs:
            #     wait(write_futs)

            filtered: Dict[str, Dict[str, float]] = {}
            for icat, d in (raw or {}).items():
                if icat not in sel_cats:
                    continue
                valid_nodes = set(AVAILABLE_NODES_BY_CAT.get(icat, []))
                for node, val in d.items():
                    if node in valid_nodes:
                        filtered.setdefault(icat, {})[node] = val
            filtered, warns = enforce_max(filtered, limit=3)

            aggregated_results = []
            for icat, d in filtered.items():
                disp_cat = self.OUT_LABEL[icat]
                for node, v in d.items():
                    local_errors = []
                    SetMin, SetMax = node2range.get(node, (None, None))
                    raw_int = int(round(v))
                    if ((SetMin is not None and not pd.isna(SetMin) and raw_int < SetMin) or
                        (SetMax is not None and not pd.isna(SetMax) and raw_int > SetMax)):
                        _add_error(local_errors, "target_value_out_of_range", None,
                                   input_value=raw_int, SetMin=SetMin, SetMax=SetMax)
                    tgt = clip_int_to_range(raw_int, (SetMin, SetMax))

                    try:
                        cur_val = float(observed[node].values[0]) if node in observed.columns else None
                    except Exception:
                        cur_val = None
                        _add_error(local_errors, "read_current_value_failed", None)

                    children, parents_all = neighbors(node)
                    children_info = nodes_with_values(children, observed, node2range)
                    parents_info  = nodes_with_values(parents_all, observed, node2range)

                    full_scale = self.ymax_map.get(
                        node,
                        SetMax if (SetMax is not None and not pd.isna(SetMax)) else 100.0,
                    )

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
                        stuid=latest_grade,
                        stu_list=stuid_list,
                        spec_child=spec_child
                    )
                    succ, thr = [], []
                    if len(fwd) == 0:
                        succ.append("Changes in <i>%s</i> would not affect other variables, since <i>%s</i> has no downstream influence." % (mapping_dict[node], mapping_dict[node]))
                        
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
                        "target": node,
                        "value": tgt,
                        "category": disp_cat,
                        "current grade": {"current_grade": cur_val, "full_grade": full_scale},
                        "target grade": {"target_grade": tgt, "full_grade": full_scale},
                        "allowable_range": {"SetMin": SetMin, "SetMax": SetMax},
                        "direct_children": children_info,
                        "direct_parents": parents_info,
                        "(forward) simulated_success_threats": {
                            "success scenario": succ,
                            "potential threats": thr,
                        },
                    }
                    if local_errors:
                        payload["errors"] = local_errors
                    aggregated_results.append(payload)

            if not aggregated_results:
                return {"mode": "forward", "student_meta": student_meta, "results": [], "warnings": warns}

            targets_slug = build_targets_slug([(r["target"], r["value"]) for r in aggregated_results])
            out_payload = {"student_meta": student_meta, "mode": "forward", "results": aggregated_results}
            if p.write_files:
                if p.child is None:
                    fp_agg = out_dir / f"{p.student_id}__forward__{targets_slug}.json"
                else:
                    fp_agg = out_dir / f"{p.student_id}__forward__{targets_slug}_{p.child}.json"
                with open(fp_agg, "w", encoding="utf-8") as f:
                    json.dump(out_payload, f, indent=4, ensure_ascii=False)
                out_payload["file_path"] = str(fp_agg)
            return out_payload

        # INVERSE
        if p.mode == "inverse":
            IMMUTABLE = {x.strip() for x in (p.immutable or '').split(',') if x.strip()}
            local_errors = []

            def parse_targets_str(s: str):
                out = []
                if not s:
                    return out
                for part in s.split(";"):
                    part = part.strip()
                    if not part:
                        continue
                    if ":" in part:
                        cat_raw, nodes_part = part.split(":", 1)
                        icat = self.DISPLAY2INTERNAL.get(cat_raw.strip(), cat_raw.strip())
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
                        except Exception:
                            _add_error(local_errors, "targets_value_not_float", None, node=n, raw=v.strip())
                            continue
                        icat_final = icat
                        if icat_final is None:
                            for _icat, nodes in AVAILABLE_NODES_BY_CAT.items():
                                if n in nodes:
                                    icat_final = _icat
                                    break
                        if icat_final is None:
                            _add_error(local_errors, "node_category_not_found", None, node=n)
                            continue
                        if icat_final not in sel_cats:
                            _add_error(local_errors, "node_not_in_selected_categories", None, node=n, icat=icat_final)
                            continue
                        out.append({"icat": icat_final, "node": n, "val": val})
                return out

            targets_items = parse_targets_str(p.targets)

            if not targets_items:
                raise HTTPException(status_code=400, detail="No targets specified for inverse mode.")

            normalized_targets = []
            for t in targets_items:
                node = t["node"]
                raw_val = float(t["val"]) ; raw_int = int(round(raw_val))
                SetMin, SetMax = node2range.get(node, (None, None))
                if ((SetMin is not None and not pd.isna(SetMin) and raw_int < SetMin) or
                    (SetMax is not None and not pd.isna(SetMax) and raw_int > SetMax)):
                    _add_error(local_errors, "target_value_out_of_range", None,
                               node=node, input_value=raw_int, SetMin=SetMin, SetMax=SetMax)
                tgt = clip_int_to_range(raw_int, (SetMin, SetMax))
                cur_val = float(observed[node].values[0]) if node in observed.columns else None
                normalized_targets.append({
                    "icat": t["icat"], "node": node, "raw_val": raw_val, "raw_int": raw_int,
                    "tgt": tgt, "SetMin": SetMin, "SetMax": SetMax, "cur_val": cur_val,
                })

            per_target_parents, per_target_children = {}, {}
            no_parent_targets = []
            for t in normalized_targets:
                node = t["node"]
                # parents_all = get_neighbors(causal_matrix, node_names, "parents", node)
                parents_all = get_ancestors(causal_matrix, node_names, node)

                children_all = get_neighbors(causal_matrix, node_names, "children", node)
                per_target_parents[node] = parents_all
                per_target_children[node] = children_all
                if not parents_all:
                    no_parent_targets.append(node)

            parents_union = set()
            for node, p_all in per_target_parents.items():
                if p_all:
                    parents_union.update(p_all)
            modifiable_union = [p for p in sorted(parents_union) if p not in IMMUTABLE]

            parent = p.parent
            # print(parent)
            if parent:
                # if parent not in parents_union:
                #     _add_error(local_errors, "parent_not_in_union_of_targets", None, parent=parent)
                if parent in IMMUTABLE:
                    _add_error(local_errors, "parent_is_immutable", None, parent=parent)
                if local_errors:
                    raise HTTPException(status_code=400, detail={"errors": local_errors})
            else:
                if not modifiable_union:
                    raise HTTPException(status_code=400, detail="No modifiable parents available for selected targets.")
                parent = modifiable_union[0]  # default pick first if not provided

            eligible_targets, skipped_no_parents, skipped_parent_not_applicable = [], [], []
            for t in normalized_targets:
                node = t["node"]
                p_all = per_target_parents.get(node, [])
                if not p_all:
                    skipped_no_parents.append(node)
                    continue
                # if parent not in p_all:
                #     skipped_parent_not_applicable.append(node)
                #     continue
                eligible_targets.append(t)

            if not eligible_targets:
                out_payload = {
                    "student_id": p.student_id,
                    "mode": "inverse",
                    "selected_parent": parent,
                    "results": [],
                    "warnings": (
                        local_errors
                        + ([f"skipped_no_parents: {skipped_no_parents}"] if skipped_no_parents else [])
                        + ([f"skipped_parent_not_applicable: {skipped_parent_not_applicable}"] if skipped_parent_not_applicable else [])
                    ),
                }
                if p.write_files:
                    fname_slug = build_targets_slug([])
                    fp_agg = out_dir / f"{p.student_id}__inverse__{fname_slug}__parent-{_slugify_token(parent)}.json"
                    with open(fp_agg, "w", encoding="utf-8") as f:
                        json.dump(out_payload, f, indent=4, ensure_ascii=False)
                    out_payload["file_path"] = str(fp_agg)
                return out_payload

            aggregated_results = []
            for t in eligible_targets:
                node = t["node"] ; tgt = t["tgt"] ; SetMin, SetMax = t["SetMin"], t["SetMax"]
                icat_of_node = t["icat"] ; cur_val = t["cur_val"]
                children = per_target_children[node]
                parents_all = per_target_parents[node]
                modifiable_here = [pp for pp in parents_all if pp not in IMMUTABLE]

                children_info = nodes_with_values(children, observed, node2range)
                parents_info_all = nodes_with_values(parents_all, observed, node2range)
                parents_info_mod = nodes_with_values(modifiable_here, observed, node2range)
                
                inv = return_msg(
                    types="cost",
                    full_data=df,
                    latest_grade=latest_grade,
                    variables_names=node_names,
                    causal_matrix=causal_matrix,
                    observed_data=observed_wnan,
                    treatment_name=parent,
                    outcome_name=node,
                    target_value=tgt,
                    stuid=latest_grade,
                    stu_list=stuid_list,
                )

                print(inv)

                print(parent)
                print(node)
                print("\n\n\n\n\n\n")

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

                full_scale = self.ymax_map.get(
                    node,
                    SetMax if (SetMax is not None and not pd.isna(SetMax)) else 100.0,
                )

                per_target_payload = {
                    "target": node,
                    "value": tgt,
                    "category": self.OUT_LABEL.get(icat_of_node, icat_of_node),
                    "current grade": {"current_grade": cur_val, "full_grade": full_scale},
                    "target grade": {"target_grade": tgt, "full_grade": full_scale},
                    "allowable_range": {"SetMin": SetMin, "SetMax": SetMax},
                    "direct_children": children_info,
                    "direct_parents": {"all": parents_info_all, "modifiable": parents_info_mod},
                    "(inverse) actions_to_be_taken": {
                        "parent": parent,
                        "optimal actions": optimal_actions,
                        "lower cost": lower_cost,
                    },
                    "source_column": parent,
                }
                aggregated_results.append(per_target_payload)

            parents_union_info = nodes_with_values(sorted(parents_union), observed, node2range)
            modifiable_union_info = nodes_with_values([pp for pp in sorted(parents_union) if pp not in IMMUTABLE], observed, node2range)

            targets_pairs_for_slug = [(t["node"], t["tgt"]) for t in normalized_targets]
            out_payload = {
                "student_id": p.student_id,
                "mode": "inverse",
                "selected_parent": parent,
                "parents_union": parents_union_info,
                "modifiable_union": modifiable_union_info,
                "results": aggregated_results,
            }
            if (local_errors) or (skipped_no_parents) or (skipped_parent_not_applicable):
                out_payload["warnings"] = []
                out_payload["warnings"].extend(local_errors)
                if skipped_no_parents:
                    out_payload["warnings"].append({"skipped_no_parents": skipped_no_parents})
                if skipped_parent_not_applicable:
                    out_payload["warnings"].append({"skipped_parent_not_applicable": skipped_parent_not_applicable})

            if p.write_files:
                fname_slug = build_targets_slug(targets_pairs_for_slug)
                fp_agg = out_dir / f"{p.student_id}__inverse__{fname_slug}__parent-{_slugify_token(parent)}.json"
                with open(fp_agg, "w", encoding="utf-8") as f:
                    json.dump(out_payload, f, indent=4, ensure_ascii=False)
                out_payload["file_path"] = str(fp_agg)
            return out_payload

        raise HTTPException(status_code=400, detail=f"Unsupported mode {p.mode}")
    
    @staticmethod
    def _atomic_write_json(fp: Path, payload: dict):
        """原子写：.tmp + replace，保证并发下不会产生半写文件"""
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_suffix(fp.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
        os.replace(tmp, fp)  # 原子替换

    def submit_write_json(self, fp: Path, payload: dict):
        """把写文件任务提交到 I/O 线程池，返回 Future"""
        return self.io_pool.submit(self._atomic_write_json, fp, payload)


# ==============================
# FastAPI app with lifespan
# ==============================
service = CausalService()
app = FastAPI(title="Counterfactual Student Workflow (stateful)", version="2.0.0")

@app.get("/health")
def health():
    return {"ok": True}

# @app.post("/run")
# def run(payload: RunPayload):
#     # If the work is heavy/CPU-bound, you can offload to the threadpool and return when done.
#     # For truly long jobs + progress reporting, consider Celery/RQ + Redis and return a job id.
#     try:
#         result = service.run(payload)
#         return JSONResponse(result)
#     except HTTPException as e:
#         raise e
#     except Exception:
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail="Internal error")

import asyncio

def replace_nan(obj):
    """
    递归地将 JSON 对象中的 NaN 替换为 'error number'
    """
    if isinstance(obj, dict):
        return {k: replace_nan(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [replace_nan(i) for i in obj]
    else:
        # 处理 numpy.nan / float('nan') / pandas.NA
        if obj is None:
            return obj
        if (isinstance(obj, float) and math.isnan(obj)) or obj is pd.NA or obj is np.nan:
            return "error number"
        return obj

@app.post("/run")
async def run(payload: RunPayload):
    try:
        loop = asyncio.get_running_loop()
        # 用计算线程池跑同步的 service.run
        result = await loop.run_in_executor(service.exec_pool, service.run, payload)
        result = replace_nan(result)
        print(result)
        return JSONResponse(result)
    except HTTPException as e:
        raise e
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal error")


# curl -sS -X POST http://localhost:8001/run -H 'Content-Type: application/json' --fail-with-body -w '\nHTTP %{http_code}\n' -d '{"mode": "catalog", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["S, E & Wellbeing"], "targets": "S, E & Wellbeing:GL_PASS_Self_regard_as_a_learner_2425=38.52", "parent": "GL_CAT4_Non_Verbal_2425", "write_files": true}'


# curl -sS -X POST http://localhost:8001/run -H 'Content-Type: application/json' --fail-with-body -w '\nHTTP %{http_code}\n' -d '{"mode": "catalog", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["S, E & Wellbeing"], "targets": "S, E & Wellbeing:GL_PASS_Self_regard_as_a_learner_2425=38.52", "parent": "GL_CAT4_Non_Verbal_2425", "write_files": true}'
