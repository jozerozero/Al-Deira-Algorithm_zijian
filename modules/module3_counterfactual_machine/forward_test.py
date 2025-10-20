# round_parallel_by_catalog.py
import asyncio
import time
import random
from typing import Tuple, List, Dict
from statistics import mean
import csv
import httpx

# ========= 基本配置 =========
URL = "http://localhost:8001/run"
STUDENT_ID = "100004"
DATASET = "kbza"
ITERATION = "8th_iteration"
MODE = "forward"         # 可改为 "inverse"/"catalog"/"pretrain"
DECIMALS = 2
MIN_REQ = 1             # 每轮最少请求数
MAX_REQ = 10             # 每轮最多请求数
ROUNDS  = 50              # 轮数
WRITE_FILES = True       # 让服务端落盘（若仅测吞吐可设为 False）
SAVE_CSV = True          # 是否把每轮指标写到 CSV

# 为复现性可固定随机种子（可注释掉）
random.seed(42)

# ========= 你的节点字典（保持一致）=========
CATEGORIES = {
    "Academics": [
        ("Arabic_Language_2324_Term1", 0.0, 100.0),
        ("Arabic_Language_2324_Term2", 0.0, 100.0),
        ("Arabic_Language_2324_Term3", 0.0, 100.0),
        ("Arabic_Language_2425_Term1", 0.0, 100.0),
        ("Arabic_Language_2425_Term2", 0.0, 100.0),
        ("Arabic_Language_2425_Term3", 0.0, 100.0),
        ("Arts_2324_Term1", 0.0, 100.0),
        ("Arts_2324_Term2", 0.0, 100.0),
        ("Arts_2324_Term3", 0.0, 100.0),
        ("Arts_2425_Term1", 0.0, 100.0),
        ("Arts_2425_Term2", 0.0, 100.0),
        ("Arts_2425_Term3", 0.0, 100.0),
        ("English_Language_2324_Term1", 0.0, 100.0),
        ("English_Language_2324_Term2", 0.0, 100.0),
        ("English_Language_2324_Term3", 0.0, 100.0),
        ("English_Language_2425_Term1", 0.0, 100.0),
        ("English_Language_2425_Term2", 0.0, 100.0),
        ("English_Language_2425_Term3", 0.0, 100.0),
        ("Islamic_Education_2324_Term1", 0.0, 100.0),
        ("Islamic_Education_2324_Term2", 0.0, 100.0),
        ("Islamic_Education_2425_Term1", 0.0, 100.0),
        ("Islamic_Education_2425_Term2", 0.0, 100.0),
        ("Islamic_Education_2425_Term3", 0.0, 100.0),
        ("Mathematics_2324_Term1", 0.0, 100.0),
        ("Mathematics_2324_Term2", 0.0, 100.0),
        ("Mathematics_2324_Term3", 0.0, 100.0),
        ("Mathematics_2425_Term1", 0.0, 100.0),
        ("Mathematics_2425_Term2", 0.0, 100.0),
        ("Mathematics_2425_Term3", 0.0, 100.0),
        ("Physical_Education_2324_Term1", 0.0, 100.0),
        ("Physical_Education_2324_Term3", 0.0, 100.0),
        ("Physical_Education_2425_Term1", 0.0, 100.0),
        ("Physical_Education_2425_Term2", 0.0, 100.0),
        ("Physical_Education_2425_Term3", 0.0, 100.0),
        ("STEAM_CCDI_2425_Term1", 0.0, 100.0),
        ("STEAM_CCDI_2425_Term2", 0.0, 100.0),
        ("STEAM_CCDI_2425_Term3", 0.0, 100.0),
        ("Science_2324_Term1", 0.0, 100.0),
        ("Science_2324_Term2", 0.0, 100.0),
        ("Science_2324_Term3", 0.0, 100.0),
        ("Science_2425_Term1", 0.0, 100.0),
        ("Science_2425_Term2", 0.0, 100.0),
        ("Science_2425_Term3", 0.0, 100.0),
        ("UAE_Social_Studies_2324_Term1", 0.0, 100.0),
        ("UAE_Social_Studies_2324_Term2", 0.0, 100.0),
        ("UAE_Social_Studies_2324_Term3", 0.0, 100.0),
        ("UAE_Social_Studies_2425_Term1", 0.0, 100.0),
        ("UAE_Social_Studies_2425_Term2", 0.0, 100.0),
        ("UAE_Social_Studies_2425_Term3", 0.0, 100.0),
    ],
    "SEWellbeing": [
        ("Attendance_2324_Term1", 0.0, 100.0),
        ("Attendance_2425_Term1", 0.0, 100.0),
        ("Attendance_2425_Term2", 0.0, 100.0),
        ("Attendance_2425_Term3", 0.0, 100.0),
        ("GL_CAT4_Non_Verbal_2425", 50.0, 150.0),
        ("GL_CAT4_Quantitative_2324", 50.0, 150.0),
        ("GL_CAT4_Quantitative_2425", 50.0, 150.0),
        ("GL_CAT4_Spacial_2324", 50.0, 150.0),
        ("GL_CAT4_Spacial_2425", 50.0, 150.0),
        ("GL_CAT4_Verbal_2324", 50.0, 150.0),
        ("GL_CAT4_Verbal_2425", 50.0, 150.0),
        ("GL_PASS_Perceived_learning_capability_2425", 0.0, 100.0),
        ("GL_PASS_Preparedness_for_learning_2425", 0.0, 100.0),
        ("GL_PASS_Self_regard_as_a_learner_2324", 0.0, 100.0),
        ("GL_PASS_Self_regard_as_a_learner_2425", 0.0, 100.0),
        ("GL_PTE_2324", 50.0, 150.0),
        ("GL_PTM_2324", 50.0, 150.0),
        ("GL_PTM_2425", 50.0, 150.0),
        ("GL_PTS_2425", 50.0, 150.0),
        ("NGRT_FORM_A_2324", 60.0, 120.0),
        ("NGRT_FORM_A_2425", 60.0, 120.0),
        ("NGRT_FORM_B_2324", 60.0, 120.0),
        ("NGRT_FORM_B_2425", 60.0, 120.0),
    ],
    "Health": [
        ("BMI", 5.0, 50.0),
        ("WHO_Zscore", -5.0, 5.0),
        ("Weight", 10.0, 150.0),
    ],
}

def sample_one_payload() -> Dict:
    """随机抽取 (category, node, value) 并构造 payload。"""
    cat = random.choice(list(CATEGORIES.keys()))
    node, low, high = random.choice(CATEGORIES[cat])
    val = round(random.uniform(low, high), DECIMALS)
    val = min(max(val, low), high)  # clip，避免越界
    return {
        "mode": MODE,
        "student_id": STUDENT_ID,
        "dataset": DATASET,
        "iteration": ITERATION,
        "categories": [cat],                  # 与 targets 中的 category 对齐
        "targets": f"{cat}:{node}={val}",
        "write_files": WRITE_FILES,
    }

async def send_one(client: httpx.AsyncClient, idx: int, payload: Dict) -> Tuple[int, int, float, str]:
    """
    返回: (序号, HTTP状态码(或-1), 单次耗时秒, 错误信息/空字符串)
    """
    t0 = time.perf_counter()
    try:
        r = await client.post(URL, json=payload)
        elapsed = time.perf_counter() - t0
        info = "" if r.is_success else (r.text[:200] if r.text else str(r.status_code))
        return idx, r.status_code, elapsed, info
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return idx, -1, elapsed, f"EXC: {e}"

def percentile(sorted_vals: List[float], p: float) -> float:
    """简易分位数：p ∈ (0,1]，基于排序后的等间距索引。"""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    idx = int(round((n - 1) * p))
    idx = max(0, min(n - 1, idx))
    return sorted_vals[idx]

async def run_one_round(client: httpx.AsyncClient, round_no: int) -> Dict:
    total = random.randint(MIN_REQ, MAX_REQ)
    payloads = [sample_one_payload() for _ in range(total)]

    tasks = [asyncio.create_task(send_one(client, i, payloads[i])) for i in range(total)]
    t0 = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t0

    ok = [r for r in results if r[1] == 200]
    fail = [r for r in results if r[1] != 200]
    lat_ok = [r[2] for r in ok]
    lat_all = [r[2] for r in results]

    lat_sorted = sorted(lat_ok)
    p50 = percentile(lat_sorted, 0.50)
    p95 = percentile(lat_sorted, 0.95)

    metrics = {
        "round": round_no,
        "size": total,
        "success": len(ok),
        "fail": len(fail),
        "wall": wall,
        "rps": (total / wall) if wall > 0 else 0.0,
        "mean_success": (mean(lat_ok) if lat_ok else 0.0),
        "p50": p50,
        "p95": p95,
        "mean_all": (mean(lat_all) if lat_all else 0.0),
    }

    # 打印本轮摘要
    print(f"[Round {round_no}] size={total}  success={metrics['success']}  fail={metrics['fail']}  "
          f"wall={wall:.2f}s  RPS={metrics['rps']:.2f}/s  "
          f"mean={metrics['mean_success']:.3f}s  p50={p50:.3f}s  p95={p95:.3f}s")

    # 若有失败，给最多 3 条示例
    if fail:
        print("  Failed samples (up to 3):")
        for i, (idx, status, elapsed, info) in enumerate(fail[:3], 1):
            print(f"    #{i}  status={status}  {elapsed:.3f}s  info={info}")

    return metrics

async def main():
    # 复用一个客户端跨多轮，提升连接复用效率
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    timeout = httpx.Timeout(60.0)

    all_metrics: List[Dict] = []
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for r in range(1, ROUNDS + 1):
            m = await run_one_round(client, r)
            all_metrics.append(m)

    # 汇总整体
    total_reqs = sum(m["size"] for m in all_metrics)
    total_ok   = sum(m["success"] for m in all_metrics)
    total_fail = sum(m["fail"] for m in all_metrics)
    total_wall = sum(m["wall"] for m in all_metrics)
    overall_rps = (total_reqs / total_wall) if total_wall > 0 else 0.0

    print("\n=== OVERALL ===")
    print(f"Rounds: {ROUNDS}  |  Total: {total_reqs}  Success: {total_ok}  Fail: {total_fail}")
    print(f"Total wall: {total_wall:.2f}s  |  Aggregate RPS: {overall_rps:.2f}/s")
    print("Per-round RPS:", [f"{m['rps']:.2f}" for m in all_metrics])

    if SAVE_CSV:
        fname = "round_metrics.csv"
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
