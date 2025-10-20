import json
import subprocess
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--iteration", type=str, default="template", help="Dataset iteration folder name, e.g. 3rd_iteration, 6th_iteration")
args = parser.parse_args()

# JSON 文件路径
json_path = Path(f"dataset/{args.iteration}/kbza/json/student_to_coarse.json")

ALLOWED = {"CYCLE1", "CYCLE2", "CYCLE3", "KG"}

# 读取 JSON 文件
with open(json_path, "r", encoding="utf-8") as f:
    student_map = json.load(f)

# 过滤出目标 student_id
filtered_ids = [
    sid for sid, grp in student_map.items()
    if isinstance(grp, str) and grp.strip().upper() in ALLOWED
]

# 循环执行 main 脚本
for student_id in student_map.keys():
    print(f"\n>>> Running for student_id={student_id}")
    subprocess.run([
        "python", "-m", "modules.module2_personalized_suggestion.main",
        f"--student_id={student_id}",
        f"--iteration={args.iteration}"   # 传给 main 脚本
    ])
