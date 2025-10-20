import random, re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
from scipy.stats import percentileofscore

# === CORE CONFIGURATION ===
IMMUTABLE_COLS: set[str] = {"Student_ID", "Name", "Gender", "Email", "Grade_Level", "DOB"}

def get_short_name(feature_in_dot: str, colmap_path: str = "./result/kbza/metadata/column_mappings.csv") -> str:
    colmap_df = pd.read_csv(colmap_path)
    dot2short = dict(zip(colmap_df["Feature_in_Dot"], colmap_df["Feature_in_Short"]))
    return dot2short.get(feature_in_dot, feature_in_dot)

# === UTILITY FUNCTIONS ===
def percentile_rank(series: pd.Series, value: float) -> float:
    """Calculate percentile rank where lower percentile = better performance."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty or pd.isna(value):
        return float("nan")
    
    pct_good = float(percentileofscore(clean.values.tolist(), float(value), kind="mean"))
    rank_pct = min(100.0, max(1.0, round(101.0 - pct_good, 1)))
    return rank_pct

def overall_status(percentile: float) -> str:
    """Determine status where lower percentile = better performance."""
    if pd.isna(percentile):
        return "No Data"
    if percentile <= 30:
        return "Good Condition"
    if percentile <= 80:
        return "Needs Attention"
    return "At Risk"

def identify_subject_type(subject: str) -> str:
    subject_lower = subject.lower()
    
    # Cognitive assessments
    if any(x in subject_lower for x in ["cat4"]):
        return "cognitive_assessment"
    
    # Language
    if any(x in subject_lower for x in ["arabic", "english", "pte", "language_literacy", "verbal", "ngrt", "abt"]):
        return "language"
    
    # STEM
    if any(x in subject_lower for x in ["math", "mathematics", "science", "steam", "ptm", "pts"]):
        return "stem"
    
    # Social
    if any(x in subject_lower for x in ["social", "islamic", "pass", "socio_emotional", "uae_social"]):
        return "social"
    
    # Arts and PE
    if any(x in subject_lower for x in ["arts", "pe", "music", "movement", "physical_education"]):
        return "arts"
    
    # Health / Physical
    if any(x in subject_lower for x in ["bmi", "weight", "height", "who_zscore", "vision"]):
        return "health_physical"
    
    # Attendance
    if "attendance" in subject_lower:
        return "attendance"
    
    # Demographics
    if any(x in subject_lower for x in ["dob", "gender", "student_id", "name", "surname", "email", "grade_level"]):
        return "demographics"
    
    # Fallback
    return "general"

def is_actionable_subject(subject: str) -> bool:
    """Check if subject is suitable for educational recommendations."""
    excluded_patterns = ["attendance", "height", "weight", "bmi", "dob", "gender", "student_id", "name", "physical", "vision", "who_zscore"]
    subject_lower = subject.lower()
    return not any(pattern in subject_lower for pattern in excluded_patterns)

def find_parent(dot_path: Path, iv: str) -> List[str]:
    """Find parent nodes from causal graph."""
    iv_clean = iv.strip().strip('"')
    parents: Set[str] = set()

    with dot_path.open(encoding="utf-8") as fh:
        inside_directed = False
        brace_depth = 0
        for line in fh:
            if "subgraph Directed" in line:
                inside_directed = True
                brace_depth = line.count("{") - line.count("}")
                continue
            if not inside_directed:
                continue

            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0:
                inside_directed = False
                continue

            if "->" not in line:
                continue

            lhs_part, rhs_part = line.split("->", 1)
            parent = lhs_part.strip().strip('"').strip()
            rhs_core = rhs_part.split("[", 1)[0].strip()
            rhs_core = rhs_core.rstrip(";").strip()
            child = rhs_core.strip('"').strip()

            if child == iv_clean:
                parents.add(parent)

    return list(parents)

def locate_graph(dataset: str, grade: str, bic_penalty=None, root: str = "."):
    """Locate the causal graph file."""
    base = Path(root) / "result" / dataset / "graphs" / "grade_level"
    
    rlcd = next(base.glob(f"{grade}_structure_rlcd*.dot"), None)
    if rlcd and rlcd.exists():
        return rlcd
    
    mvges = next(base.glob(f"{grade}_structure_mvges*.dot"), None)
    if mvges and mvges.exists():
        return mvges
    
    raise FileNotFoundError(f"No graph .dot found under {base} for grade='{grade}'.")

# === WARM AND NATURAL ANALYSIS FUNCTIONS ===
def analyze_learning_situation(cohort_df, student_id, subject, parents):
    """Analyze learning situation with clearer causal logic."""
    student_row = cohort_df[cohort_df["Student_ID"].astype(str) == str(student_id)]
    if student_row.empty:
        return None
    
    student_data = student_row.iloc[0]
    subject_pct = percentile_rank(cohort_df[subject], student_data[subject])
    
    if pd.isna(subject_pct):
        return None
    
    # Find factors with meaningful differences (potential causal relationships)
    relevant_factors = []
    
    for parent in parents:
        if parent == subject or parent not in cohort_df.columns or not is_actionable_subject(parent):
            continue
            
        parent_pct = percentile_rank(cohort_df[parent], student_data[parent])
        if pd.isna(parent_pct):
            continue
        
        # Look for meaningful differences that suggest causal relationships
        difference = abs(subject_pct - parent_pct)
        if difference > 20:  # Require larger difference for clearer causal inference
            relevant_factors.append({
                "factor": parent,
                "percentile": parent_pct,
                "subject_percentile": subject_pct,
                "difference": difference
            })
    
    # Sort by most significant difference (strongest potential causal relationship)
    relevant_factors.sort(key=lambda x: x["difference"], reverse=True)
    
    return {
        "subject": subject,
        "subject_percentile": subject_pct,
        "status": overall_status(subject_pct),
        "relevant_factors": relevant_factors[:2] if relevant_factors else [],
        "priority": "high" if subject_pct > 80 else "medium" if subject_pct > 30 else "low"
    }



def create_warm_recommendations(subject, subject_pct, relevant_factors):
    """Create warm, encouraging recommendations."""
    subject_type = identify_subject_type(subject)
    status = overall_status(subject_pct)
    
    recommendations = []
    
    if status == "At Risk":
        if subject_type == "cognitive_assessment":
            recommendations.extend([
                "With brief, engaging logic or pattern activities, the student may start to experience small successes that build confidence in problem-solving",
                "Breaking problems into small, manageable steps may help them approach challenges more calmly",
                "Using everyday situations to practice reasoning could gradually strengthen their thinking skills"
            ])
        elif subject_type == "language":
            recommendations.extend([
                "By engaging with short stories or texts that match their interests, the student may gradually improve reading fluency while enjoying the process",
                "Practicing simple conversations about familiar topics could make expressing ideas feel easier and more natural",
                "Playing word or storytelling games may support vocabulary growth and keep learning fun"
            ])
        elif subject_type == "stem":
            recommendations.extend([
                "By practicing in short, focused sessions, the student may gradually build confidence and feel more comfortable applying new concepts",
                "Exploring simple hands-on experiments could help them connect abstract ideas to real-life examples",
                "Celebrating small successes during practice may boost motivation and persistence"
            ])
        elif subject_type == "social":
            recommendations.extend([
                "With guided discussion and connections to personal experiences, they may gradually develop analytical and interpretive skills",
                "Using stories or visuals to explore history and culture could make concepts easier to understand",
                "Asking and discussing questions about the world around them may encourage curiosity and critical thinking"
            ])
        elif subject_type == "arts":
            recommendations.extend([
                "Exploring short, enjoyable creative activities may help the student experience small successes and build confidence",
                "Linking arts projects to personal interests can increase engagement",
                "Celebrating small achievements may boost motivation and enjoyment"
            ])
        elif subject_type == "health_physical":
            recommendations.extend([
                "Encouraging consistent physical activity may support overall health and energy",
                "Simple daily routines can help develop positive habits",
                "Monitoring progress gradually may motivate continued engagement"
            ])
        else:  # attendance, demographics, general
            recommendations.extend([
                "With consistent, supportive feedback, they may strengthen learning habits and motivation",
                "Setting small, achievable goals could help them experience steady progress",
                "Observing and reflecting on their own learning may gradually build confidence and independence"
            ])
            
    elif status == "Needs Attention":
        if subject_type == "cognitive_assessment":
            recommendations.extend([
                "Spending a few minutes on short thinking exercises could help them feel more confident when tackling tricky questions",
                "Working through problems step by step with guidance may clarify their understanding",
                "Practicing reasoning in real-life contexts could help transfer skills more effectively"
            ])
        elif subject_type == "language":
            recommendations.extend([
                "Reading short texts at a comfortable level and discussing them briefly could make language learning more enjoyable and build fluency",
                "Writing short notes or simple stories about topics they like may strengthen expression",
                "Talking about familiar topics in conversation could improve comfort with language use"
            ])
        elif subject_type == "stem":
            recommendations.extend([
                "Trying hands-on experiments or simple real-life examples could make abstract concepts clearer and easier to remember",
                "Short guided practice sessions may help them consolidate understanding of key ideas",
                "Applying concepts to everyday problems could make learning more meaningful and engaging"
            ])
        elif subject_type == "social":
            recommendations.extend([
                "Talking about topics in connection with real-life experiences might help them see the relevance and enjoy learning more",
                "Using timelines, maps, or visuals may clarify relationships and sequences",
                "Discussing questions with guidance could encourage thoughtful reflection and understanding"
            ])
        elif subject_type == "arts":
            recommendations.extend([
                "Short, structured creative sessions may help develop skills steadily",
                "Trying different media or art forms can maintain curiosity and engagement",
                "Reflecting on completed work may help consolidate learning"
            ])
        elif subject_type == "health_physical":
            recommendations.extend([
                "Maintaining consistent exercise and nutrition routines can support steady improvement",
                "Tracking simple goals may increase motivation",
                "Gradually introducing new healthy habits helps build confidence and autonomy"
            ])
        else:  # attendance, demographics, general
            recommendations.extend([
                "Trying small, achievable goals and noticing each success may boost confidence and motivation",
                "Experimenting with different learning approaches could help them discover what works best",
                "Regular reflection on progress may encourage positive learning habits"
            ])
            
    else:  # Good Condition
        if subject_type == "cognitive_assessment":
            recommendations.extend([
                "Introducing more challenging puzzles could help them think even more strategically",
                "Explaining their reasoning to others may consolidate understanding and confidence",
                "Reflecting on problem-solving approaches could strengthen transferable thinking skills"
            ])
        elif subject_type == "language":
            recommendations.extend([
                "Exploring a variety of texts and discussing ideas could broaden their perspective and comprehension",
                "Writing creatively or sharing opinions may refine expression and clarity",
                "Participating in discussions or peer review could enhance critical thinking and communication"
            ])
        elif subject_type == "stem":
            recommendations.extend([
                "Taking on small projects or experiments could deepen their understanding and application of concepts",
                "Independent inquiry tasks may strengthen problem-solving and curiosity",
                "Presenting findings and reflecting on outcomes could enhance scientific reasoning"
            ])
        elif subject_type == "social":
            recommendations.extend([
                "Discussing perspectives from different sources or contexts might help them develop a broader understanding",
                "Engaging in debates or simulations may strengthen analytical and evaluative skills",
                "Researching topics independently could promote critical thinking and depth of insight"
            ])
        elif subject_type == "arts":
            recommendations.extend([
                "Exploring new creative projects may expand skills and imagination",
                "Collaborating with peers can reinforce learning and teamwork",
                "Sharing and reflecting on creative work fosters confidence and curiosity"
            ])
        elif subject_type == "health_physical":
            recommendations.extend([
                "Taking on new physical challenges may enhance strength and confidence",
                "Tracking progress can motivate continued engagement",
                "Incorporating variety in routines keeps activities enjoyable and effective"
            ])
        else:  # attendance, demographics, general
            recommendations.extend([
                "Taking on enrichment activities that align with their strengths could further motivate and challenge them",
                "Mentoring peers or working collaboratively may consolidate knowledge and leadership skills",
                "Exploring new topics beyond the curriculum could foster curiosity and autonomy"
            ])

    return recommendations[:2]




def create_encouraging_contributions(factor_info, subject, subject_pct):
    """Create warm, encouraging explanations for key factors."""
    factor_name = get_short_name(factor_info["factor"])
    factor_pct = factor_info["percentile"]
    subject = get_short_name(subject)
    
    if pd.isna(factor_pct):
        return "This factor relationship needs more data to provide meaningful insights."
    
    # Get status for clearer understanding
    factor_status = overall_status(factor_pct)
    
    if factor_pct > subject_pct + 20:  # Factor is significantly worse
        return f"<i>{factor_name}</i> (Top {factor_pct:.1f}%) is a factor that may be making <i>{subject}</i> more challenging."
    elif factor_pct < subject_pct - 20:  # Factor is significantly better
        if factor_pct <= 30:  # Factor is actually good
            return f"<i>{factor_name}</i> is a relatively strength factor (Top {factor_pct:.1f}%) that could help support progress in <i>{subject}</i>."
        else:  # Factor is better but not great
            return f"<i>{factor_name}</i> shows relatively better performance (Top {factor_pct:.1f}%) and can provide some support for <i>{subject}</i>."
    else:  # Similar performance
        if factor_pct <= 30:  # Both are doing well
            return f"<i>{factor_name}</i> is developing well (Top {factor_pct:.1f}%) alongside <i>{subject}</i> - together they may reinforce each other positively."
        else:  # Both need work
            return f"<i>{factor_name}</i> (Top {factor_pct:.1f}%) and <i>{subject}</i> could both benefit from focused attention and practice to improve together."

def create_natural_explanations(analysis_result, recommendations):
    """Create natural, conversational explanations."""
    if not analysis_result:
        return "", ""
    
    subject = get_short_name(analysis_result["subject"])
    subject_pct = analysis_result["subject_percentile"]
    status = analysis_result["status"]
    relevant_factors = analysis_result["relevant_factors"]
    subject_type = identify_subject_type(subject)
    
    # Create warm, personalized questions
    if status == "At Risk":
        question = f"What support would help your student with <i>{subject}</i>?"
    elif status == "Needs Attention":
        question = f"How can we help your student improve in <i>{subject}</i>?"
    else:  # Good Condition
        question = f"How can we build on your student's success in <i>{subject}</i>?"
    
    # Create warm, encouraging tips
    if relevant_factors:
        factor = relevant_factors[0]
        factor_name = get_short_name(factor["factor"])
        factor_pct = factor["percentile"]
        rec_text = recommendations[0] if recommendations else ""

        if factor_pct > subject_pct + 20:  # Factor is worse - explains the problem
            if status == "At Risk":
                tip = f"Your student is working hard in <i>{subject}</i>, but <i>{factor_name}</i> may be making progress more challenging. {rec_text}."
            elif status == "Needs Attention":
                tip = f"Your student is making progress in <i>{subject}</i>, though <i>{factor_name}</i> might need some additional focus. {rec_text}."
            else:  # Good Condition
                tip = f"Your student is doing very well in <i>{subject}</i>, even with some challenges in <i>{factor_name}</i>. {rec_text}."

        elif factor_pct < subject_pct - 20:  # Factor is better
            if factor_pct <= 30:  # Factor is actually good
                if status == "At Risk":
                    tip = f"While <i>{subject}</i> needs extra attention right now, your student shows strong ability in <i>{factor_name}</i>, which can be helpful. {rec_text}."
                elif status == "Needs Attention":
                    tip = f"Your student is developing steadily in <i>{subject}</i> and demonstrates real strength in <i>{factor_name}</i>. {rec_text}."
                else:  # Good Condition
                    tip = f"Your student is doing really well in <i>{subject}</i>! Their strength in <i>{factor_name}</i> is encouraging and supports continued growth. {rec_text}."
            else:  # Factor is better but not great
                if status == "At Risk":
                    tip = f"<i>{subject}</i> is challenging right now, though <i>{factor_name}</i> shows some positive progress. {rec_text}."
                elif status == "Needs Attention":
                    tip = f"Your student is developing in <i>{subject}</i>, and <i>{factor_name}</i> shows some encouraging progress as well. {rec_text}."
                else:  # Good Condition
                    tip = f"Your student is thriving in <i>{subject}</i>, building nicely on their developing skills in <i>{factor_name}</i>. {rec_text}."

        else:  # Similar performance
            if status == "At Risk":
                tip = f"<i>{subject}</i> is challenging for your student right now, with similar patterns in <i>{factor_name}</i>. {rec_text}."
            elif status == "Needs Attention":
                tip = f"Your student is developing steadily in <i>{subject}</i>, alongside related skills in <i>{factor_name}</i>. {rec_text}."
            else:  # Good Condition
                tip = f"Your student is doing wonderfully in <i>{subject}</i>, showing consistent strength across related areas like <i>{factor_name}</i>. {rec_text}."
    else:
        # Warm responses when no factors found
        rec_text = recommendations[0] if recommendations else ""

        if status == "At Risk":
            tip = f"<i>{subject}</i> is challenging for your student right now, but with the right support, improvement is definitely possible. {rec_text}."
        elif status == "Needs Attention":
            tip = f"Your student is developing nicely in <i>{subject}</i>. {rec_text}."
        else:  # Good Condition
            tip = f"Your student is thriving in <i>{subject}</i>! {rec_text}."

    return question, tip

def generate_question_and_tip(iv, stu_row, cohort, dot_path) -> dict:
    """Generate logically consistent suggestions."""
    parents = find_parent(dot_path, iv)
    valid_parents = [p for p in parents if p != iv and is_actionable_subject(p)]
    
    student_id = str(stu_row["Student_ID"])
    
    # Calculate subject percentile
    iv_pct = percentile_rank(cohort[iv], stu_row[iv])
    if pd.isna(iv_pct):
        return None
        
    status = overall_status(iv_pct)
    
    # Perform analysis with stricter criteria for meaningful relationships
    analysis_result = analyze_learning_situation(cohort, student_id, iv, valid_parents)
    if not analysis_result:
        return None
    
    # Generate recommendations and explanations
    recommendations = create_warm_recommendations(iv, iv_pct, analysis_result["relevant_factors"])
    question, tip = create_natural_explanations(analysis_result, recommendations)
    
    # Handle key factors with clearer causal logic
    key_factors = []
    has_meaningful_factors = False
    
    if analysis_result["relevant_factors"]:
        for factor_info in analysis_result["relevant_factors"][:2]:  # Max 2 factors
            if not pd.isna(factor_info["percentile"]):
                contribution = create_encouraging_contributions(factor_info, iv, iv_pct)
                key_factors.append({
                    "factor": factor_info["factor"],
                    "percentile": round(factor_info["percentile"], 1),
                    "relation": "parent",
                    "contribution": contribution
                })
                has_meaningful_factors = True
    
    # Only add explanation if no meaningful factors found
    if not has_meaningful_factors:
        explanation = "At this stage, no single factor has been identified as directly affecting this area. Additional data across multiple dimensions would help provide a clearer understanding."

        # subject_type = identify_subject_type(iv)
        
        # if subject_type == "cognitive_assessment":
        #     explanation = "This assessment measures independent thinking abilities that develop through targeted practice."
        # elif subject_type == "language":
        #     explanation = "This language skill develops primarily through reading, vocabulary work, and communication practice."
        # elif subject_type == "stem":
        #     explanation = "This subject builds through hands-on problem-solving and conceptual understanding."
        # elif subject_type == "social":
        #     explanation = "This subject builds through hands-on problem-solving and conceptual understanding."
        # else:
        #     explanation = "This skill area develops independently and benefits from focused, consistent practice."
        
        key_factors.append({
            "factor": "Independent Skill Area",
            "percentile": None,
            "relation": "explanation",
            "contribution": explanation,
            "priority": "low"
        })
    
    return {
        "question": question,
        "status": status,
        "tip": tip,
        "key_factors": key_factors
    }

def prepare_iv_table(cohort, student_id, dot_path, target_suggestions=4, exclusion=None):
    """Prepare logical, actionable suggestions with better prioritization."""
    exclusion = IMMUTABLE_COLS.union(exclusion or set())

    if student_id not in cohort["Student_ID"].astype(str).values:
        raise ValueError(f"Student {student_id} not found in cohort df")

    stu_row = cohort.loc[cohort["Student_ID"].astype(str) == student_id].iloc[0]
    num_cols = cohort.select_dtypes("number").columns
    iv_candidates = [c for c in num_cols if c not in exclusion and is_actionable_subject(c)]
    
    if not iv_candidates:
        raise ValueError("No eligible IV columns found - adjust exclusion list.")

    # Calculate percentiles and categorize
    all_subjects = []
    for iv in iv_candidates:
        pct = percentile_rank(cohort[iv], stu_row[iv])
        if not pd.isna(pct):
            all_subjects.append((iv, pct, overall_status(pct)))
    
    # Pre-generate all suggestions to check for meaningful key_factors
    all_suggestions = []
    for iv, pct, status in all_subjects:
        suggestion = generate_question_and_tip(iv, stu_row, cohort, dot_path)
        if suggestion is not None:
            # Check if this suggestion has meaningful key factors (causal relationships)
            has_causal_factors = any(
                kf.get("relation") == "parent" and kf.get("percentile") is not None 
                for kf in suggestion["key_factors"]
            )
            all_suggestions.append((suggestion, pct, status, has_causal_factors))
    
    # Sort suggestions: prioritize meaningful causal relationships, then severity
    def sort_key(item):
        suggestion, pct, status, has_causal_factors = item
        severity_score = {"At Risk": 3, "Needs Attention": 2, "Good Condition": 1}[status]
        return (-int(has_causal_factors), -severity_score, -pct)
    
    all_suggestions.sort(key=sort_key)
    
    # Select balanced mix prioritizing meaningful insights
    selected_suggestions = []
    
    # First, get suggestions with meaningful causal factors
    suggestions_with_factors = [s for s in all_suggestions if s[3]]
    selected_suggestions.extend(suggestions_with_factors[:3])
    
    # Then ensure we have different statuses for balance
    remaining_slots = target_suggestions - len(selected_suggestions)
    if remaining_slots > 0:
        remaining_suggestions = [s for s in all_suggestions if s not in selected_suggestions]
        
        # Try to get at least one "Good Condition" for emotional balance
        good_suggestions = [s for s in remaining_suggestions if s[2] == "Good Condition"]
        if good_suggestions and remaining_slots > 0:
            selected_suggestions.append(good_suggestions[0])
            remaining_slots -= 1
            remaining_suggestions.remove(good_suggestions[0])
        
        # Fill remaining with highest priority
        selected_suggestions.extend(remaining_suggestions[:remaining_slots])
    
    # Extract final suggestions
    final_suggestions = [s[0] for s in selected_suggestions[:target_suggestions]]
    tips_flat = [kf["contribution"] for suggestion in final_suggestions for kf in suggestion["key_factors"]]
    
    # Enhanced debug output
    total_with_factors = len(suggestions_with_factors)
    
    print(f"Debug: Student {student_id} - Learning profile:")
    print(f"  Total actionable subjects: {len(all_suggestions)}")
    print(f"  Subjects with causal factors: {total_with_factors}")
    print(f"  Selected suggestions: {len(final_suggestions)}")
    for i, suggestion in enumerate(final_suggestions, 1):
        status = suggestion['status']
        has_factors = any(kf.get('relation') == 'parent' for kf in suggestion['key_factors'])
        print(f"    {i}. {status} - {'with causal factors' if has_factors else 'independent skill'}")
    
    return final_suggestions, tips_flat