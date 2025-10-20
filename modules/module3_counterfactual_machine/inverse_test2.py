#!/usr/bin/env python3
"""
遍历所有 (effect, treatment) 组合，针对每个组合在 [SetMin, SetMax] 内
取 5 个等距目标值，按顺序向 FastAPI inverse 端点发送请求。

示例参考：
curl -X POST http://localhost:8001/run -H "Content-Type: application/json" \
  -d '{"mode":"inverse","student_id":"100010","dataset":"kbza","iteration":"8th_iteration",\
       "categories":["Academics"],"targets":"Academics:Arabic_Language_2324_Term1=80",\
       "write_files":true,"parent":"UAE_Social_Studies_2324_Term1"}'
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple
import json
import sys
try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - fallback only when httpx 不可用
    httpx = None
    import urllib.error
    import urllib.request
import numpy as np
import pandas as pd

pd.set_option("future.no_silent_downcasting", True)

# --- 常量配置 ---
URL = "http://localhost:8001/run"
DATASET = "kbza"
ITERATION = "8th_iteration"
STUDENT_ID = "100010"
MODE = "inverse"
WRITE_FILES = True
IMMUTABLE = {"Gender", "Student_ID"}
NUM_TARGET_POINTS = 5
DECIMALS = 2
TIMEOUT = 60.0

OUT_LABEL = {
    "Academics": "Academics",
    "SEWellbeing": "S, E & Wellbeing",
    "Health": "Health",
}

# --- 项目路径 ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --- 项目工具 ---
from modules.module1_causal_graph.m1_utils.utils_main import prepare_paths, load_kbza
from modules.module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from modules.module3_counterfactual_machine.m3_utils.utils_main import (
    build_catalog,
    get_neighbors,
    prepare_causal_matrix,
)


def _linspace_inclusive(lo: float, hi: float, points: int) -> List[float]:
    if not math.isfinite(lo) or not math.isfinite(hi):
        return []
    if points <= 1:
        return [float(lo)]
    if lo == hi:
        return [float(lo)] * points
    vals = np.linspace(float(lo), float(hi), points)
    return [round(float(v), DECIMALS) for v in vals]


def build_payloads(selected_categories: Optional[Iterable[str]]) -> List[Tuple[Dict, Dict]]:
    latest_grade, class_csv, _, _ = prepare_paths(ITERATION, STUDENT_ID)
    full_df, _, _, _, _ = load_kbza(DATASET, latest_grade, class_csv, module="module3")

    observed_row = (
        full_df[full_df["Student_ID"] == int(STUDENT_ID)]
        .iloc[0:1]
        .reset_index(drop=True)
    )

    dot_path = locate_graph(DATASET, latest_grade)
    causal_matrix, node_names = prepare_causal_matrix(dot_path)

    catalog, nodes_by_cat, node2subject, node2range = build_catalog(
        latest_grade=latest_grade,
        df_student=observed_row,
        node_names=node_names,
        feature_summary_path=Path("./result/kbza/metadata/feature_summary.xlsx"),
        colmap_path=Path("./result/kbza/metadata/column_mappings.csv"),
        out_label=OUT_LABEL,
    )

    if selected_categories:
        cats_internal = [c for c in OUT_LABEL if OUT_LABEL[c] in selected_categories or c in selected_categories]
    else:
        cats_internal = list(OUT_LABEL.keys())

    payloads: List[Tuple[Dict, Dict]] = []

    for icat in cats_internal:
        display_cat = OUT_LABEL.get(icat, icat)
        nodes = nodes_by_cat.get(icat, [])
        if not nodes:
            continue

        for effect in nodes:
            parents = get_neighbors(causal_matrix, node_names, "parents", effect)
            parents = [p for p in parents if p not in IMMUTABLE]
            if not parents:
                continue

            setmin, setmax = node2range.get(effect, (None, None))
            if setmin is None or pd.isna(setmin) or setmax is None or pd.isna(setmax):
                continue

            try:
                lo = float(setmin)
                hi = float(setmax)
            except Exception:
                continue

            target_values = _linspace_inclusive(lo, hi, NUM_TARGET_POINTS)
            if not target_values:
                continue

            for parent in parents:
                for value in target_values:
                    payload = {
                        "mode": MODE,
                        "student_id": STUDENT_ID,
                        "dataset": DATASET,
                        "iteration": ITERATION,
                        "categories": [display_cat],
                        "targets": f"{display_cat}:{effect}={value}",
                        "parent": parent,
                        "write_files": WRITE_FILES,
                    }
                    meta = {
                        "category": display_cat,
                        "effect": effect,
                        "parent": parent,
                        "target_value": value,
                        "setmin": lo,
                        "setmax": hi,
                    }
                    payloads.append((payload, meta))

    return payloads


def _post_with_urllib(url: str, payload: Dict, timeout: float) -> Tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            text = resp.read().decode("utf-8", errors="ignore")
            return status, text
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="ignore")
        return exc.code, text
    except urllib.error.URLError as exc:
        raise RuntimeError(f"URLError: {exc}") from exc


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="遍历 (effect,parent) 组合，并在 SetMin/SetMax 间取 5 个目标值逐一调用 inverse 接口。"
    )
    parser.add_argument("--url", default=URL, help="FastAPI inverse 接口地址")
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="可选，限制类别（显示名或内部名），不填则遍历全部",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印请求负载，不实际发送",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="可选，最多发送多少条请求（调试用）",
    )
    args = parser.parse_args(argv)

    payloads = build_payloads(args.categories)
    if not payloads:
        print("未构建出任何 inverse 请求，检查学生或类别配置。")
        return

    print(f"总计构建 {len(payloads)} 条 inverse 请求。")
    if args.dry_run:
        for payload, meta in payloads:
            print(json.dumps({"meta": meta, "payload": payload}, ensure_ascii=False))
        return

    limit = args.limit if args.limit is not None else len(payloads)
    limit = min(limit, len(payloads))

    success = 0
    failure = 0

    if httpx is not None:
        with httpx.Client(timeout=TIMEOUT) as client:  # type: ignore[call-arg]
            for idx, (payload, meta) in enumerate(payloads[:limit], start=1):
                try:
                    resp = client.post(args.url, json=payload)
                    if resp.is_success:
                        success += 1
                        print(
                            f"[{idx}/{limit}] OK  parent={meta['parent']} -> effect={meta['effect']}  target={meta['target_value']}  status={resp.status_code}"
                        )
                    else:
                        failure += 1
                        print(
                            f"[{idx}/{limit}] FAIL status={resp.status_code} parent={meta['parent']} effect={meta['effect']} target={meta['target_value']}"
                        )
                        print(f"  response: {resp.text}")
                except Exception as exc:
                    failure += 1
                    print(
                        f"[{idx}/{limit}] ERROR parent={meta['parent']} effect={meta['effect']} target={meta['target_value']} -> {exc}"
                    )
    else:
        for idx, (payload, meta) in enumerate(payloads[:limit], start=1):
            try:
                status, text = _post_with_urllib(args.url, payload, TIMEOUT)
                if 200 <= status < 300:
                    success += 1
                    print(
                        f"[{idx}/{limit}] OK  parent={meta['parent']} -> effect={meta['effect']}  target={meta['target_value']}  status={status}"
                    )
                else:
                    failure += 1
                    print(
                        f"[{idx}/{limit}] FAIL status={status} parent={meta['parent']} effect={meta['effect']} target={meta['target_value']}"
                    )
                    if text:
                        print(f"  response: {text}")
            except Exception as exc:
                failure += 1
                print(
                    f"[{idx}/{limit}] ERROR parent={meta['parent']} effect={meta['effect']} target={meta['target_value']} -> {exc}"
                )

    print(f"\n完成，共发送 {limit} 条请求；成功 {success}，失败 {failure}。")


if __name__ == "__main__":
    main()
