import re
from collections import defaultdict

def categorize_columns_kbza(columns):
    """
    Automatically group column names into categories based on their prefixes or exact matches.

    Args:
        columns (List[str]): A list of column names (strings) from the dataset.

    Returns:
        Dict[str, Set[str]]: A dictionary mapping category names to sets of corresponding column names.
    """

    # Define known category prefixes or exact column names
    CATEGORY_PREFIXES = {
        # Demographic info
        '1. Personal Info': ['Gender', 'Grade_Level', 'Student_ID'],
        '2. Health Info': ['Weight', 'BMI', 'WHO_Zscore', 'Height', 'Vision_Level'],
        # GL Standardized Tests
        '2. GL PTE': ['GL_PTE'],
        '2. GL PTM': ['GL_PTM'],
        '2. GL PTS': ['GL_PTS'],
        '2. GL NGRT': ['NGRT'],
        '2. GL PASS': ['GL_PASS'],
        '2. GL CAT4': ['GL_CAT4'],
        '2. GL ASQ3': ['ASQ3'],
        # EAL and ABT
        '3. EAL & ABT': ['EAL_PROGRAM', 'ABT', 'Achieve_3000', 'NWEA_MAP_SPRING', 'ASQ3_FU'],
        # PG Core Subjects
        '4. PG - Core Subjects': [
            'English_Language', 'Mathematics', 'Science', 'RWI', 'PE_Music', 'Language_Literacy', 'Math_Physical', 'Socio_Emotional',
            'Arabic_Language', 'Islamic_Education', 'UAE_Social_Studies'
        ],
        # PG Enrichment
        '5. PG - Enrichment': [
            'Arts', 'Drama', 'Music', 'Physical Education',
            'STEAM_CCDI', 'Moral_Education', 'Attendance', 'Tardiness'
        ],
    }

    # Initialize a dictionary to hold categorized columns
    categorized = defaultdict(set)

    for col in columns:
        matched = False
        # Try matching each column with known categories
        for category, prefixes in CATEGORY_PREFIXES.items():
            for prefix in prefixes:
                # Either exact match or prefix match
                if col == prefix or col.startswith(prefix):
                    categorized[category].add(col)
                    matched = True
                    break
            if matched:
                break
        # If no match found, mark as Uncategorized
        if not matched:
            categorized['Uncategorized'].add(col)

    return dict(categorized)
