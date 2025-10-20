#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Action Center (static v1)
------------------------
- Produces a fixed set of outputs for the parent's Action Center experience.
- Designed with clear extension points so you can later plug in personalization
  from your algorithm modules without changing the output schema.

Run:
  python action_center.py \
    --student_id 100001 \
    --dataset kbza \
    --iteration template

The file is saved at:
  ./result/{dataset}/action_center/action_center_{student_id}.json
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import argparse
import sys
import json
from typing import Any, Dict, List, Optional

# ------------------------------------------------------------------
# Project imports (kept lightweight; only for meta & saving)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from module1_causal_graph.m1_utils.utils_main import prepare_paths, grade_to_cycle
except Exception:
    prepare_paths = None  # type: ignore
    grade_to_cycle = None  # type: ignore

try:
    from module4_actual_performance.m4_utils.utils_main import (
        save_output,
        build_student_meta,
        compute_age_years,
        load_kbza_trend,
    )
except Exception:
    # Minimal fallbacks if the utilities are not available (for portability)
    def save_output(output: Dict[str, Any], out_dir: Path, filename: str) -> Path:  # type: ignore
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)
        return path

    def build_student_meta(observed_data, *, student_id: str, dataset: str, iteration: str, cycle: str, latest_grade: str) -> Dict[str, Any]:  # type: ignore
        return {
            "student_id": student_id,
            "dataset": dataset,
            "iteration": iteration,
            "name": "",
            "surname": "",
            "dob": "",
            "cycle": cycle,
            "grade": latest_grade,
        }

    def compute_age_years(observed_data) -> Optional[int]:  # type: ignore
        return None

    def load_kbza_trend(data_path):  # type: ignore
        import pandas as pd
        return pd.DataFrame(), pd.DataFrame(), None, None, []

# ------------------------------------------------------------------
# Personalization hooks (stubs) — replace with your algorithms later
# ------------------------------------------------------------------
class PersonalizationHooks:
    """Extension points for future ML/Rules engines.

    All methods accept the same arguments so you can wire in data-driven logic
    without changing the call sites. For now they return fixed content.
    """

    def actions(self, *, observed, cohort, student_id: str) -> List[Dict[str, Any]]:
        # 4 fixed actions (2 levels)
        return [
            {
                "impact_level": "High Impact",
                "title": "Start a small indoor herb garden",
                "description": (
                    "Growing herbs like basil, mint, or parsley can improve air quality and provide "
                    "fresh ingredients for cooking. Start with 2-3 easy-to-grow varieties."
                ),
                "estimated_time": "15 min setup",
            },
            {
                "impact_level": "High Impact",
                "title": "Create a weekly study snapshot",
                "description": (
                    "Each Sunday, quickly review upcoming topics and due dates with your child. "
                    "Set one achievable goal per subject for the week."
                ),
                "estimated_time": "10 min weekly",
            },
            {
                "impact_level": "Optional",
                "title": "Meal prep 3 healthy lunches",
                "description": (
                    "Prepare nutritious lunches for the week ahead. Focus on balanced meals with protein, "
                    "vegetables, and whole grains."
                ),
                "estimated_time": "45 min setup",
            },
            {
                "impact_level": "Optional",
                "title": "Family reading time",
                "description": (
                    "Choose a short story or chapter book to read together and discuss one idea or new word each day."
                ),
                "estimated_time": "15 min daily",
            },
        ]

    def key_insights(self, *, observed, cohort, student_id: str) -> List[Dict[str, str]]:
        return [
            {
                "title": "Strong Reading Comprehension",
                "description": "Student shows excellent performance in English due to consistent reading habits and vocabulary development.",
            },
            {
                "title": "Math Concept Gaps",
                "description": "Recent decline in math scores suggests difficulty with algebraic concepts introduced last month.",
            },
        ]

    def what_if(self, *, observed, cohort, student_id: str) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Extra Math Practice",
                "direct_effect": {"Mathematics": "+15"},
                "spillover_effects": [
                    {"metric": "Science", "from": 78, "to": 85}
                ],
            },
            {
                "name": "Peer Reading Groups",
                "direct_effect": {"NGRT": "+10"},
                "spillover_effects": [
                    {"metric": "English Language", "from": 78, "to": 87}
                ],
            },
        ]

    def practical_tips(self, *, observed, cohort, student_id: str) -> Dict[str, str]:
        return {
            "Reading Enhancement": "Set up a cozy reading corner and establish a daily 15-minute reading ritual before bedtime.",
            "Math Practice": "Incorporate math into daily activities like cooking measurements and shopping calculations.",
        }

    def conversation_starters(self, *, observed, cohort, student_id: str) -> List[str]:
        return [
            "What was the most interesting thing you learned in science today?",
            "Can you explain this math concept to me like I'm your age?",
            "What book character would you want as a friend and why?",
        ]

    def suggested_projects(self, *, observed, cohort, student_id: str) -> List[Dict[str, str]]:
        return [
            {"title": "Science Projects", "description": "Simple hands-on experiments and activities that families can try together at home."},
            {"title": "Reading Together", "description": "Read the same book together and discuss chapters weekly."},
            {"title": "Math Puzzles", "description": "Weekly logic puzzles and brain teasers to enhance problem-solving."},
        ]


# ------------------------------------------------------------------
# JSON builders
# ------------------------------------------------------------------

def build_action_center_payload(*, hooks: PersonalizationHooks, observed, cohort, student_meta: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "student_meta": student_meta,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "action_center": {
            "actions": hooks.actions(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "key_insights": hooks.key_insights(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "what_if_scenarios": hooks.what_if(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "practical_tips": hooks.practical_tips(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "conversation_starters": hooks.conversation_starters(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "suggested_projects": hooks.suggested_projects(observed=observed, cohort=cohort, student_id=str(student_meta.get("student_id", ""))),
            "version": "1.0.0",
            "personalization": {"enabled": False},
        },
    }
    return payload


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Generate Action Center (static v1, algorithm-ready)")
    p.add_argument("--student_id", type=str, default="100001")
    p.add_argument("--dataset", type=str, default="kbza", choices=["kbza", "cusp"])
    p.add_argument("--iteration", type=str, default="template")
    p.add_argument("--out_dir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Try to gather minimal student meta using existing utilities (optional)
    latest_grade = ""
    cycle = ""
    observed = None
    cohort = None

    if prepare_paths is not None:
        try:
            latest_grade, grade_csvpath, _, _ = prepare_paths(args.iteration, args.student_id)
            cycle = grade_to_cycle(latest_grade) if grade_to_cycle else ""
            # Load cohort (if available) to support future personalization hooks
            causal_df, all_df, _, _, _ = load_kbza_trend(grade_csvpath)
            # Slice one-row observed for the student
            try:
                srow = causal_df[causal_df["Student_ID"] == int(args.student_id)]
                observed = srow.iloc[0:1].reset_index(drop=True) if not srow.empty else None
            except Exception:
                observed = None
            cohort = all_df
        except Exception:
            # If anything fails, keep graceful fallbacks
            observed, cohort = None, None

    # Student meta (build from observed if possible)
    try:
        student_meta = build_student_meta(
            observed if observed is not None else None,
            student_id=args.student_id,
            dataset=args.dataset,
            iteration=args.iteration,
            cycle=cycle,
            latest_grade=latest_grade,
        )
        # Age, if we have a DOB
        try:
            age = compute_age_years(observed) if observed is not None else None
            if age is not None:
                student_meta["age"] = int(age)
        except Exception:
            pass
    except Exception:
        student_meta = {
            "student_id": args.student_id,
            "dataset": args.dataset,
            "iteration": args.iteration,
            "cycle": cycle,
            "grade": latest_grade,
        }

    # Build payload using hooks (static content for now)
    hooks = PersonalizationHooks()
    payload = build_action_center_payload(hooks=hooks, observed=observed, cohort=cohort, student_meta=student_meta)

    # Save
    out_dir = args.out_dir or Path(f"./result/{args.dataset}/action_center")
    out_path = save_output(payload, out_dir=out_dir, filename=f"action_center_{args.student_id}.json")
    print(f"\n>>> Action Center saved to: {out_path}")


if __name__ == "__main__":
    main()
