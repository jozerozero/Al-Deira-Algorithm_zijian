import re
from collections import defaultdict

def categorize_columns_cusp(columns):
    """
    Automatically group column names into categories based on their prefixes or exact matches.

    Args:
        columns (List[str]): A list of column names (strings) from the dataset.

    Returns:
        Dict[str, Set[str]]: A dictionary mapping category names to sets of corresponding column names.
    """

    # Define known category prefixes or exact column names
    CATEGORY_PREFIXES = {
        '1. Personal Information': [
            'Gender', 'Month_of_Birth', 'Attendance', 'Term',
            'Free_School_Meals_Eligibility', 'Pupil_Premium',
            'Special_Educational_Needs', 'English_as_an_Additional_Language', 'Hub_Pupil'
        ],
        '2. Reading': ['Reading_'],
        '3. Maths': ['Maths_'],
        '4. Writing': ['Writing_'],
        '5. SPAG': ['SPAG_'],
        '6. EYPS': ['EYPS_'],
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
