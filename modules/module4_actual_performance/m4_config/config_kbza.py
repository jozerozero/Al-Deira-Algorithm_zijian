from typing import Dict, List


AVAIALBLE_TERMS = ["2324_Term1", "2324_Term2", "2324_Term3", "2425_Term1", "2425_Term2", "2425_Term3"]

# Non-actionable attributes
IMMUTABLE_INSIGHTS = {
    "Gender": "Gender may shape learning experiences, but it is not something the student can change.",
    "DOB": "Age (from date of birth) may affect maturity and learning pace, but it is not adjustable.",
    "Name": "Name is an identifier and does not directly influence learning outcomes.",
    "Surname": "Surname is an identifier and does not directly influence learning outcomes.",
    "Student_ID": "Student_ID is an identifier and does not influence academic performance."
}

PCT_BENCHMARKS: Dict[str, List[Dict]] = {
    # ABT：70–100 Above；50–69.99 Inline；0–49.99 Below
    "abt_pct": [
        {"range": (70.0, 100.0), "desc": "Above"},
        {"range": (50.0, 69.99), "desc": "Inline"},
        {"range": (0.0, 49.99),  "desc": "Below"},
    ],
    # GL：六档（Very High … Very Low）
    "gl_pct": [
        {"range": (90.0, 100.0), "desc": "Very High"},
        {"range": (80.0, 89.99), "desc": "Above Average"},
        {"range": (70.0, 79.99), "desc": "Average"},
        {"range": (60.0, 69.99), "desc": "Low Average"},
        {"range": (50.0, 59.99), "desc": "Below Average"},
        {"range": (0.0, 49.99),  "desc": "Very Low"},
    ],
}

BENCHMARKS: Dict[str, List[Dict]] = {
    # ------------------------------
    # INTERNAL - KG & Cycle 1 (Grades 1–5)
    # ------------------------------
    "internal_cycle1": [
        {"range": (90, 100), "letter": "EX", "desc": "Exceeding"},
        {"range": (80, 89.99), "letter": "MA", "desc": "Mastering"},
        {"range": (70, 79.99), "letter": "ME", "desc": "Meeting"},
        {"range": (60, 69.99), "letter": "AP", "desc": "Approaching"},
        {"range": (50, 59.99), "letter": "DE", "desc": "Developing"},
        {"range": (0, 49.99), "letter": "EM", "desc": "Emerging"},
    ],

    # ------------------------------
    # INTERNAL - Cycle 2 (Grades 6–8)
    # ------------------------------
    "internal_cycle2": [
        {"range": (97, 100), "letter": "A+", "desc": "Outstanding Achievement"},
        {"range": (93, 96.99), "letter": "A", "desc": "Outstanding Achievement"},
        {"range": (90, 92.99), "letter": "A-", "desc": "Outstanding Achievement"},
        {"range": (87, 89.99), "letter": "B+", "desc": "High Achievement"},
        {"range": (83, 86.99), "letter": "B", "desc": "High Achievement"},
        {"range": (80, 82.99), "letter": "B-", "desc": "High Achievement"},
        {"range": (77, 79.99), "letter": "C+", "desc": "Competent Achievement"},
        {"range": (73, 76.99), "letter": "C", "desc": "Competent Achievement"},
        {"range": (70, 72.99), "letter": "C-", "desc": "Competent Achievement"},
        {"range": (67, 69.99), "letter": "D+", "desc": "Limited Achievement"},
        {"range": (63, 66.99), "letter": "D", "desc": "Limited Achievement"},
        {"range": (60, 62.99), "letter": "D-", "desc": "Limited Achievement"},
        {"range": (57, 59.99), "letter": "E+", "desc": "Very Limited Achievement"},
        {"range": (53, 56.99), "letter": "E", "desc": "Very Limited Achievement"},
        {"range": (50, 52.99), "letter": "E-", "desc": "Very Limited Achievement"},
        {"range": (0, 49.99), "letter": "F", "desc": "Failed"},
    ],

    # ------------------------------
    # INTERNAL - Cycle 3 (Grades 9–12)
    # ------------------------------
    "internal_cycle3": [
        {"range": (97, 100), "letter": "A+", "desc": "Outstanding Achievement"},
        {"range": (93, 96.99), "letter": "A", "desc": "Outstanding Achievement"},
        {"range": (90, 92.99), "letter": "A-", "desc": "Outstanding Achievement"},
        {"range": (87, 89.99), "letter": "B+", "desc": "High Achievement"},
        {"range": (83, 86.99), "letter": "B", "desc": "High Achievement"},
        {"range": (80, 82.99), "letter": "B-", "desc": "High Achievement"},
        {"range": (77, 79.99), "letter": "C+", "desc": "Competent Achievement"},
        {"range": (73, 76.99), "letter": "C", "desc": "Competent Achievement"},
        {"range": (70, 72.99), "letter": "C-", "desc": "Competent Achievement"},
        {"range": (67, 69.99), "letter": "D+", "desc": "Limited Achievement"},
        {"range": (63, 66.99), "letter": "D", "desc": "Limited Achievement"},
        {"range": (60, 62.99), "letter": "D-", "desc": "Limited Achievement"},
        {"range": (0, 59.99), "letter": "F", "desc": "Failed"},
    ],
    # ------------------------------
    # ABT (Arabic, Islamic, Social Studies)
    # ------------------------------
    "abt_g1_8": [
        {"range": (17.5, 25), "letter": "-", "desc": "Above"},
        {"range": (12.5, 17.49), "letter": "-", "desc": "Inline"},
        {"range": (0, 12.49), "letter": "-", "desc": "Below"},
    ],
    "abt_g9_12": [
        {"range": (17.5, 25), "letter": "-", "desc": "Above"},
        {"range": (12, 17.49), "letter": "-", "desc": "Inline"},
        {"range": (0, 11.99), "letter": "-", "desc": "Below"},
    ],
    "abt_social": [
        {"range": (17.5, 25), "letter": "-", "desc": "Above"},
        {"range": (12.5, 7.49), "letter": "-", "desc": "Inline"},
        {"range": (0, 12.49), "letter": "-", "desc": "Below"},
    ],

    # ------------------------------
    # GL Education (CAT4, PTE, PTM, NGRT, PASS etc.)
    # SAS & Stanine
    # ------------------------------
    "gl_sas": [
        {"range": (126, 999), "letter": "-", "desc": "Very High", "category": "Above"},
        {"range": (112, 125), "letter": "-", "desc": "Above Average", "category": "Above"},
        {"range": (104, 111), "letter": "-", "desc": "Above Average", "category": "Above"},
        {"range": (97, 103), "letter": "-", "desc": "Average", "category": "Inline"},
        {"range": (89, 96), "letter": "-", "desc": "Low Average", "category": "Inline"},
        {"range": (74, 88), "letter": "-", "desc": "Below Average", "category": "Below"},
        {"range": (0, 73), "letter": "-", "desc": "Very Low", "category": "Below"},
    ],
    "gl_stanine": [
        {"range": (8, 9), "letter": "-", "desc": "Very High", "category": "Above"},
        {"range": (7, 7), "letter": "-", "desc": "Above Average", "category": "Above"},
        {"range": (6, 6), "letter": "-", "desc": "Above Average", "category": "Above"},
        {"range": (5, 5), "letter": "-", "desc": "Average", "category": "Inline"},
        {"range": (4, 4), "letter": "-", "desc": "Low Average", "category": "Inline"},
        {"range": (3, 3), "letter": "-", "desc": "Below Average", "category": "Below"},
        {"range": (1, 2), "letter": "-", "desc": "Very Low", "category": "Below"},
    ]
}

# =========================
# Trend & Recommendation templates
# =========================
TREND_TEMPLATES = {
    "increasing":      "<b>Trend</b>: Steady improvement in <i>{subject}</i> across terms—an excellent trajectory.",
    "decreasing":      "<b>Trend</b>: Declining performance in <i>{subject}</i> across terms—attention needed.",
    "fluctuating":     "<b>Trend</b>: Fluctuating performance in <i>{subject}</i> across terms—showing potential but requiring attention.",
    "stable_positive": "<b>Trend</b>: Stable and strong performance in <i>{subject}</i>—keep up the trajectory!",
    "stable_negative": "<b>Trend</b>: Stable performance in <i>{subject}</i> over time—additional excitement may help.",
    "stable_static":   "<b>Trend</b>: Only one value is available for <i>{subject}</i> (≈{p:.1f}th percentile). More data are needed for trend analysis.",
    "sudden_positive": "<b>Trend</b>: Sudden improvement in <i>{subject}</i> from {from_term} to {to_term}—an encouraging breakthrough!",
    "sudden_negative": "<b>Trend</b>: Sudden decline in <i>{subject}</i> from {from_term} to {to_term}—requires investigation.",
    # 保留原有 sudden 作为后备
    "sudden": "<b>Trend</b>: Sudden change in <i>{subject}</i> from {from_term} to {to_term}—requires investigation."
}

REASON_TEMPLATES = {
    # 不提供因果展开
    "increasing":  "The student appears increasingly engaged in <i>{subject}</i>.",
    "decreasing":  "The student's interest in <i>{subject}</i> needs improvement.",
    # 提供主要原因
    "fluctuating": "The student interest in <i>{subject}</i> varies considerably; likely contributing factors include <i>{causes}</i>.",
    "sudden":      "A sudden change is observed around <i>{term}</i>; likely drivers include <i>{causes}</i>.",
    "stable":      "Performance is stable in <i>{subject}</i>; primary influences include <i>{causes}</i>."
}



# TREND_TEMPLATES = {
#     "increasing": [
#         "The student has shown steady improvement in {subject}, with progress evident across terms.",
#         "Performance in {subject} has been consistently growing, suggesting stronger skills and confidence.",
#         "In {subject}, there is clear upward progress across recent terms, reflecting positive learning momentum.",
#         "Encouragingly, {subject} scores have been climbing, showing that current efforts are paying off.",
#         "{subject} demonstrates a positive trajectory, which is a sign of growing competence.",
#         "Across the terms, {subject} has improved step by step, building a stronger foundation."
#     ],
#     "decreasing": [
#         "Performance in {subject} has declined over recent terms, suggesting the student may need extra support.",
#         "We observe a downward pattern in {subject}, highlighting areas that may benefit from reinforcement.",
#         "The student's results in {subject} have been falling, which may signal challenges that need timely attention.",
#         "Recent {subject} scores indicate a possible struggle, and closer support could be helpful.",
#         "{subject} appears to be trending downward, suggesting that intervention strategies may be needed.",
#         "A consistent decline in {subject} highlights the importance of reviewing study habits or learning approaches."
#     ],
#     "fluctuating": [
#         "The student's performance in {subject} has been inconsistent, with ups and downs across terms.",
#         "Results in {subject} show fluctuation, which may reflect both strengths and areas needing stability.",
#         "There has been variation in {subject} performance, suggesting the need for consistent guidance.",
#         "{subject} results move between highs and lows, showing both potential and areas that need steadiness.",
#         "Performance in {subject} is somewhat uneven, indicating that maintaining focus and practice could help.",
#         "Mixed outcomes in {subject} suggest opportunities for building greater stability across terms."
#     ],
#     "stable": [
#         "Performance in {subject} has remained steady across terms, reflecting a solid foundation.",
#         "The student has maintained a consistent level in {subject}, which provides a good base for further growth.",
#         "Results in {subject} are stable, showing reliability and readiness for new challenges.",
#         "A consistent performance in {subject} demonstrates dependability, though further growth can be encouraged.",
#         "In {subject}, the student is holding steady, suggesting a secure grasp of the material.",
#         "{subject} has remained balanced over time, providing confidence in continued progress."
#     ]
# }

# # --- Extra pools for parent sentences (randomized) ---
# STATIC_PARENT_TEMPLATES = [
#     "{p} is stable at {v:.1f}%, suggesting it is not a major driver of changes in {s}.",
#     "{p} has remained steady ({v:.1f} percentile), which means other factors likely explain variation in {s}.",
#     "Since {p} is consistent at {v:.1f}%, it is unlikely to be a source of fluctuation in {s}.",
#     "{p} shows little variation ({v:.1f} percentile), indicating a neutral role in {s}.",
#     "{p} remains steady around {v:.1f}%, so its contribution to {s} may be limited.",
#     "With {p} holding at {v:.1f}%, other influences likely explain changes in {s}."
# ]

# # YEARLY_PARENT_TEMPLATES = [
# #     "{p} shows yearly differences ({vals}), which may have influenced {s}.",
# #     "Across years, {p} fluctuates ({vals}), potentially shaping the outcomes in {s}.",
# #     "{p} varies year by year ({vals}), suggesting it has an impact on {s}.",
# #     "Yearly changes in {p} ({vals}) appear connected with the performance trend in {s}.",
# #     "Inter-year variation in {p} ({vals}) may be related to shifts observed in {s}."
# # ]

# YEARLY_PARENT_TEMPLATES = [
#     "{p} shows yearly differences, which may have influenced {s}.",
#     "Across years, {p} fluctuates, potentially shaping the outcomes in {s}.",
#     "{p} varies year by year, suggesting it has an impact on {s}.",
#     "Yearly changes in {p} appear connected with the performance trend in {s}.",
#     "Inter-year variation in {p} may be related to shifts observed in {s}."
# ]

# TERMWISE_PARENT_SUMMARY_TEMPLATES = [
#     "In {term}, likely drivers: {parents}.",
#     "{term}: key influences include {parents}.",
#     "During {term}, {parents} appear most relevant.",
#     "{term} shows strongest links with {parents}.",
#     "For {term}, the most related factors are {parents}."
# ]
