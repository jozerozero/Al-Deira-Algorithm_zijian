# Demographic / immutable fields to exclude from IV list.  Extend as needed.
IMMUTABLE_COLS: set[str] = {
    "Student_ID",
    "Name", 
    "Gender",
    "Email",
    "Grade_Level",
    "DOB",
    # Add physical/biological measurements that cannot be "improved" through learning
    "Height",
    "Weight", 
    "BMI",
    # Add attendance-related columns that should be handled differently
    "Attendance_2324_Term1",
    "Attendance_2324_Term2", 
    "Attendance_2324_Term3",
    "Attendance_2425_Term1",
    "Attendance_2425_Term2",
    "Attendance_2425_Term3",
    # Add other non-academic measurements as needed
}

# Columns that represent behavioral/attendance patterns rather than academic skills
BEHAVIORAL_COLS: set[str] = {
    "Attendance_2324_Term1", "Attendance_2324_Term2", "Attendance_2324_Term3",
    "Attendance_2425_Term1", "Attendance_2425_Term2", "Attendance_2425_Term3",
    "Punctuality", "Participation", "Engagement"
}

# Physical/biological measurements that are not learning outcomes
PHYSICAL_COLS: set[str] = {
    "Height", "Weight", "BMI", "Age_Months", "Physical_Development"
}

# === REFINED QUESTION TEMPLATES FOR TEACHERS AND PARENTS ===
QUESTION_TEMPLATES = [
    "How can we best support this student's growth in <i>{iv}</i>?",
    "What learning areas might be affecting progress in <i>{iv}</i>?", 
    "Are there strengths in other subjects that could help with <i>{iv}</i>?",
    "Which foundational skills should we focus on to improve <i>{iv}</i>?",
    "What prerequisite knowledge might need reinforcement for <i>{iv}</i>?",
    "How does this student's <i>{iv}</i> development compare to their other subjects?",
    "What does this student's performance pattern in <i>{iv}</i> suggest about their learning needs?"
]

QUESTION_TO_FN = {
    QUESTION_TEMPLATES[0]: "answer_improvement",
    QUESTION_TEMPLATES[1]: "answer_limiting_factors", 
    QUESTION_TEMPLATES[2]: "answer_spillover",
    QUESTION_TEMPLATES[3]: "answer_upstream_causes",
    QUESTION_TEMPLATES[4]: "answer_skill_dependencies", 
    QUESTION_TEMPLATES[5]: "answer_performance",
    QUESTION_TEMPLATES[6]: "answer_fast_or_slow",
}