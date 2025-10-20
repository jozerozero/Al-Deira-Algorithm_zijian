#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: configuration.py
@time: 07/29/2025 19:09
@desc: Define feature category mappings and exclusion rules
"""

GRADE_ORDER = {
    "KG1": 1, "KG2": 2,
    "G1": 3, "G2": 4, "G3": 5, "G4": 6,
    "G5": 7, "G6": 8, "G7": 9, "G8": 10,
    "G9": 11, "G10": 12, "G11": 13, "G12": 14
}

CATEGORY_MAP = {
    "KG": {
        "time_invariant_feat": ["Personal Information"],
        "yearly_change_feat": ["ASQ3", "ASQ3 FU", "RWI-Assignment"],
        "termly_change_feat": [
            "Language, Literacy & Communication (Arabic)",
            "Math, Physical & Natural Environment",
            "Socio, Emotional & Values Development",
            "PE, Music, and Movement",
            "Language, Literacy & Communication (English)",
            "RWI",
            "Attendance", "Tardiness",
        ],
    },
    "CYCLE1": {
        "time_invariant_feat": ["Personal Information"],
        "yearly_change_feat": [
            "GL PTE", "GL PTM",
            "GL PTS", "NGRT",
            "GL PASS", "GL CAT4",
            "ARABIC READING LEVEL", "RWI-Assignment"
        ],
        "termly_change_feat": [
            "English Language", "Mathematics", "Science", "Arabic Language",
            "Islamic Education", "UAE Social Studies", "Arts", "Drama", "Music", "RWI",
            "Physical Education", "STEAM/CCDI", "Attendance", "Tardiness", 
        ],
    },
    "CYCLE2": {
        "time_invariant_feat": ["Personal Information"],
        "yearly_change_feat": [
            "GL PTE", "GL PTM",
            "GL PTS", "NGRT",
            "GL PASS", "GL CAT4", "ABT",
            "EAL PROGRAM - CEFR LEVEL", "ABT READING LEVEL", "Achieve 3000",
            "NWEA MAP SPRING", "SOCIAL STUDIES BENCHMARKING TEST",
        ],
        "termly_change_feat": [
            "English Language", "Mathematics", "Science", "Arabic Language",
            "Islamic Education", "UAE Social Studies", "Arts", "Drama", "Music", "Moral Education",
            "Physical Education", "STEAM/CCDI", "Attendance", "Tardiness",
        ],
    },
    "CYCLE3": {
        "time_invariant_feat": ["Personal Information"],
        "yearly_change_feat": [
            "GL PTE", "GL PTM",
            "GL PTS", "NGRT",
            "GL PASS", "GL CAT4", "ABT",
            "EAL PROGRAM - CEFR LEVEL", "ABT READING LEVEL", "Achieve 3000",
            "NWEA MAP SPRING", "SOCIAL STUDIES BENCHMARKING TEST",
        ],
        "termly_change_feat": [
            "English Language", "Mathematics", "Science", "Arabic Language",
            "Islamic Education", "UAE Social Studies", "Arts", "Drama", "Music",
            "Physical Education", "STEAM/CCDI", "Attendance", "Tardiness",
        ],
    },
}

DROP_KEYWORDS = [
    "stanine", "reading age", "pass level",
    "eal program", "group", 
    "abt reading level", "arabic reading level", "arabic reading skills", "based on expected score", 
    "achieve 3000", "adek (moe)/ kbza ", "lexile goal", "proficiency level", "college and career readiness", "achieve 3K",
    "nwea map spring", "benchmark", 
    "target reference", "tsg final", "tpg final", "sg", "lg", "expected level per grade", 
    "expectations", 
    "asq3 fu", 'total average',
    "arts_arts", "arts_music", "arts_drama",
    "boy", "eoy", 
    "standard age score", "total raw score", 
    "spelling score", "grammar and punctuation score", "narrative score", "non-narrative score", 
    "number", "algebra", "ratio, proportion and rates of change", "geometry and measures", "probability", "statistics",
    "fluency in facts and procedures score", "fluency in conceptual understanding score", "problem solving score", "mathematical reasoning score",
    "biology score", "chemistry score", "physics score",
    "form a", "form b",
    # "science_biology_", "science_chemistry_", "science_physics_", "science_health_",
    ]

EAL_SUBCOLS_TO_REMOVE = [
    # "speaking", "writing", 
    "grammar / vocabulary", "group", 
    "language proficiency based on current target level"
]
