# round_parallel_inverse_http.py
# 并发随机发送 inverse 请求（每轮 10~60 个），记录时间与吞吐指标；若请求失败则打印可复现的 curl 命令
import asyncio
import time
import random
from typing import Tuple, List, Dict, Any
from statistics import mean
import csv
import httpx
from pathlib import Path
import sys
import os
import json

import pandas as pd
pd.set_option("future.no_silent_downcasting", True)

# ========= 基本配置 =========
URL = "http://localhost:8001/run"   # 你的服务地址，与 curl 一致
STUDENT_ID = "100004"
DATASET = "kbza"                    # ["kbza", "cusp"]
ITERATION = "8th_iteration"         # 与你 curl 示例一致
MODE = "inverse"
DECIMALS = 2

# 每轮随机并发请求数范围
MIN_REQ = 10
MAX_REQ = 60
ROUNDS  = 5

WRITE_FILES = True                  # 服务端是否落盘（压吞吐可设 False）
SAVE_CSV = True                     # 输出每轮指标 CSV
SAMPLES_PER_NODE = 5                # 每个(节点, 父节点)采样多少个目标值用于候选池
IMMUTABLE = {"Gender", "Student_ID"}
SELECTED_CATEGORIES = None          # None=全部；或 ["Academics","SEWellbeing"] / ["Health"]

# 为复现性可固定随机种子（可注释掉）
random.seed(42)

# ========= OUT_LABEL（targets里的类别名用显示名）=========
OUT_LABEL = {
    "Academics": "Academics",
    "SEWellbeing": "S, E & Wellbeing",
    "Health": "Health",
}

# ========= 将工程根目录（包含 modules/）加入 sys.path =========
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../Al-Deira-Algorithm
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ========= 从现有项目导入工具 =========
from modules.module1_causal_graph.m1_utils.utils_main import prepare_paths, load_kbza
from modules.module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from modules.module3_counterfactual_machine.m3_utils.utils_main import (
    prepare_causal_matrix,
    build_catalog,
    get_neighbors,
)

import shlex


def build_curl_from_payload(url: str, payload: Dict[str, Any]) -> str:
    """把一次请求还原为一条可复现的 curl 命令（带 body）。"""
    body = json.dumps(payload, ensure_ascii=False)
    # 用单引号包裹；内部单引号转义为 '\''（bash 惯用写法）
    body_escaped = body.replace("'", r"'\''")
    url_escaped = shlex.quote(url)  # 避免URL里有特殊字符
    # 注意：%{http_code} 里的花括号要转义成 %{{http_code}}
    return (
        f"curl -sS -X POST {url_escaped} "
        f"-H 'Content-Type: application/json' "
        f"--fail-with-body "
        f"-w '\\nHTTP %{{http_code}}\\n' "
        f"-d '{body_escaped}'"
    )


# ========= 构造 inverse payload 候选池 =========
def build_inverse_payloads() -> List[Dict[str, Any]]:
    latest_grade, class_csv, _, _ = prepare_paths(ITERATION, STUDENT_ID)
    df, _, _, _, _ = load_kbza(DATASET, latest_grade, class_csv, module="module3")
    observed = df[df["Student_ID"] == int(STUDENT_ID)].iloc[0:1].reset_index(drop=True)
    observed = observed.dropna(axis=1, how="any")

    dot_path = locate_graph(DATASET, latest_grade)
    causal_matrix, node_names = prepare_causal_matrix(dot_path)

    catalog, AVAILABLE_NODES_BY_CAT, node2subject, node2range = build_catalog(
        latest_grade=latest_grade,
        df_student=observed,
        node_names=node_names,
        feature_summary_path=Path("./result/kbza/metadata/feature_summary.xlsx"),
        colmap_path=Path("./result/kbza/metadata/column_mappings.csv"),
        out_label=OUT_LABEL,
    )

    cats_internal = list(OUT_LABEL.keys()) if not SELECTED_CATEGORIES else list(SELECTED_CATEGORIES)
    payloads: List[Dict[str, Any]] = []

    for icat in cats_internal:
        display_cat = OUT_LABEL[icat]  # targets 用显示名
        nodes = AVAILABLE_NODES_BY_CAT.get(icat, [])
        if not nodes:
            continue

        for node in nodes:
            parents_all = get_neighbors(causal_matrix, node_names, "parents", node)
            parents_mod = [p for p in parents_all if p not in IMMUTABLE]
            if not parents_mod:
                continue

            setmin, setmax = node2range.get(node, (None, None))
            if setmin is None or pd.isna(setmin) or setmax is None or pd.isna(setmax):
                continue

            for parent in parents_mod:
                for _ in range(SAMPLES_PER_NODE):
                    val = round(random.uniform(float(setmin), float(setmax)), DECIMALS)
                    if val < setmin: val = float(setmin)
                    if val > setmax: val = float(setmax)

                    payloads.append({
                        "mode": MODE,
                        "student_id": STUDENT_ID,
                        "dataset": DATASET,
                        "iteration": ITERATION,
                        "categories": [display_cat],
                        "targets": f"{display_cat}:{node}={val}",
                        "parent": parent,
                        "write_files": WRITE_FILES,
                    })

    # 额外加入一条你给的“最小”inverse 请求（无 parent），用于复现场景
    payloads.append({
        "mode": "inverse",
        "student_id": STUDENT_ID,
        "dataset": DATASET,
        "iteration": ITERATION,
        "categories": ["Academics"],
        "targets": "Academics:Arabic_Language_2425_Term2=80.58",
        "write_files": WRITE_FILES
    })

    return payloads

async def send_one(client: httpx.AsyncClient, idx: int, payload: Dict[str, Any]) -> Tuple[int, int, float, str, Dict[str, Any], str]:
    """
    返回: (序号, HTTP状态码(或-1), 单次耗时秒, 错误信息/空字符串, 原始payload, response_text/空)
    """
    t0 = time.perf_counter()
    resp_text = ""
    try:
        r = await client.post(URL, json=payload)
        elapsed = time.perf_counter() - t0
        resp_text = r.text or ""
        info = "" if r.is_success else (resp_text if resp_text else str(r.status_code))
        return idx, r.status_code, elapsed, info, payload, resp_text
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return idx, -1, elapsed, f"EXC: {e}", payload, resp_text

def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    idx = int(round((n - 1) * p))
    idx = max(0, min(n - 1, idx))
    return sorted_vals[idx]

async def run_one_round(client: httpx.AsyncClient, round_no: int, candidate_payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not candidate_payloads:
        raise RuntimeError("No inverse payloads available to send.")

    k = random.randint(MIN_REQ, MAX_REQ)
    random.shuffle(candidate_payloads)
    payloads = candidate_payloads[:k]

    tasks = [asyncio.create_task(send_one(client, i, payloads[i])) for i in range(k)]
    t0 = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t0

    ok   = [r for r in results if r[1] == 200]
    fail = [r for r in results if r[1] != 200]
    lat_ok  = [r[2] for r in ok]
    lat_all = [r[2] for r in results]

    lat_sorted = sorted(lat_ok)
    p50 = percentile(lat_sorted, 0.50)
    p95 = percentile(lat_sorted, 0.95)

    metrics = {
        "round": round_no,
        "size": k,
        "success": len(ok),
        "fail": len(fail),
        "wall": wall,
        "rps": (k / wall) if wall > 0 else 0.0,
        "mean_success": (mean(lat_ok) if lat_ok else 0.0),
        "p50": p50,
        "p95": p95,
        "mean_all": (mean(lat_all) if lat_all else 0.0),
    }

    print(f"[Round {round_no}] size={k}  success={metrics['success']}  fail={metrics['fail']}  "
          f"wall={wall:.2f}s  RPS={metrics['rps']:.2f}/s  "
          f"mean={metrics['mean_success']:.3f}s  p50={p50:.3f}s  p95={p95:.3f}s")

    # 打印所有失败请求（含可复现的 cURL）
    if fail:
        print(f"  --- Failed requests (count={len(fail)}) ---")
        for (idx, status, elapsed, info, payload, resp_text) in fail:
            print(f"  [FAIL #{idx}] status={status}  {elapsed:.3f}s")
            print(f"    payload      : {json.dumps(payload, ensure_ascii=False)}")
            curl_cmd = build_curl_from_payload(URL, payload)
            print(f"    repro (curl) : {curl_cmd}")
            if resp_text:
                print(f"    response     : {resp_text}")
            else:
                print(f"    response     : <empty>")
            print("  ------------------------------------------")

    return metrics

async def main():
    candidate_payloads = build_inverse_payloads()
    print(f"[prep] Built {len(candidate_payloads)} inverse payloads.")

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    timeout = httpx.Timeout(60.0)

    all_metrics: List[Dict[str, Any]] = []
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for r in range(1, ROUNDS + 1):
            m = await run_one_round(client, r, candidate_payloads)
            all_metrics.append(m)

    total_reqs = sum(m["size"] for m in all_metrics)
    total_ok   = sum(m["success"] for m in all_metrics)
    total_fail = sum(m["fail"] for m in all_metrics)
    total_wall = sum(m["wall"] for m in all_metrics)
    overall_rps = (total_reqs / total_wall) if total_wall > 0 else 0.0

    print("\n=== OVERALL (INVERSE) ===")
    print(f"Rounds: {ROUNDS}  |  Total: {total_reqs}  Success: {total_ok}  Fail: {total_fail}")
    print(f"Total wall: {total_wall:.2f}s  |  Aggregate RPS: {overall_rps:.2f}/s")
    print("Per-round RPS:", [f"{m['rps']:.2f}" for m in all_metrics])

    if SAVE_CSV:
        fname = "round_metrics_inverse.csv"
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["round","size","success","fail","wall","rps","mean_success","p50","p95","mean_all"]
            )
            w.writeheader()
            w.writerows(all_metrics)
        print(f"[saved] {fname}")

if __name__ == "__main__":
    asyncio.run(main())
