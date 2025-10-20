import random
from typing import Dict, List, Union, Optional

# -------------------------
# 20 teacher-tone templates
# Placeholders:
# {T}, {T_old}, {T_new}, {Y}, {Y_old}, {Y_new}, {unit},
# {T_change_word}, {Y_change_word}, {T_delta}, {Y_delta}
# -------------------------
TEMPLATES = [
    "If your {T} moves from {T_old}{unit} to {T_new}{unit} ({T_change_word} by {T_delta}{unit}), your {Y} is likely to {Y_change_word} to {Y_new}{unit}.",
    "Improving your {T} from {T_old}{unit} to {T_new}{unit} could help raise your {Y} to {Y_new}{unit}.",
    "If your performance in {T} drops from {T_old}{unit} to {T_new}{unit}, your {Y} may also {Y_change_word} to {Y_new}{unit}.",
    "When you adjust your {T} to {T_new}{unit}, it often leads to your {Y} changing to about {Y_new}{unit}.",
    "By raising {T} from {T_old}{unit} to {T_new}{unit}, you can expect your {Y} to {Y_change_word} by {Y_delta}{unit}.",
    "A decrease in {T} (from {T_old}{unit} to {T_new}{unit}) tends to cause {Y} to {Y_change_word} as well.",
    "Your {Y} result of {Y_new}{unit} can be partly explained by your change in {T} from {T_old}{unit} to {T_new}{unit}.",
    "If you work on improving {T}, moving from {T_old}{unit} to {T_new}{unit}, we often see {Y} improve to around {Y_new}{unit}.",
    "Raising {T} to {T_new}{unit} may have a positive effect on {Y}, bringing it closer to {Y_new}{unit}.",
    "Lowering {T} from {T_old}{unit} to {T_new}{unit} can lead to a drop in {Y} to {Y_new}{unit}.",
    "Once your {T} reaches {T_new}{unit}, we can expect your {Y} to {Y_change_word} to {Y_new}{unit}.",
    "Improving {T} by {T_delta}{unit} might support your {Y} going up to {Y_new}{unit}.",
    "If your {T} performance weakens (from {T_old}{unit} to {T_new}{unit}), your {Y} could also be affected, moving to {Y_new}{unit}.",
    "When your {T} changes, it can directly influence {Y} — as seen in your move from {Y_old}{unit} to {Y_new}{unit}.",
    "A higher {T} score, such as {T_new}{unit}, often correlates with a better {Y} result, like {Y_new}{unit}.",
    "Working on {T} and bringing it to {T_new}{unit} could be a good way to help your {Y} reach {Y_new}{unit}.",
    "If your {T} falls from {T_old}{unit} to {T_new}{unit}, it might cause your {Y} to {Y_change_word} to {Y_new}{unit}.",
    "Your change in {T} ({T_old}{unit} → {T_new}{unit}) has likely contributed to the change in {Y} ({Y_old}{unit} → {Y_new}{unit}).",
    "When your {T} improves, your {Y} tends to improve as well — in this case, from {Y_old}{unit} to {Y_new}{unit}.",
    "Keeping your {T} strong at around {T_new}{unit} can help maintain or even improve your {Y} to {Y_new}{unit}."
]

def _round_delta(d: float) -> Union[int, float]:
    """Neat rounding: cast to int if very close; otherwise keep few decimals."""
    return int(d) if abs(d - int(d)) < 1e-9 else round(d, 4)

def _change_word_en(new: float, old: float) -> str:
    if new > old:
        return "increase"
    elif new < old:
        return "decrease"
    else:
        return "stay the same"

def render_teacher_feedback(
    treatment_name: str,
    outcome_name: str,
    result: Dict[str, float],
    unit: str = "points",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None
) -> str:
    """
    Generate one teacher-tone English sentence given a single result dict.

    Parameters
    ----------
    treatment_name : str
        Name of the treatment (parent node), e.g., "Algebra".
    outcome_name : str
        Name of the outcome (child node), e.g., "Mathematics".
    result : dict
        Must contain keys:
            - "current_treatment": observed_value of treatment (float)
            - "required_treatment": target treatment value (float)
            - "current_outcome"  : current outcome value (float)
            - "achieved_outcome" : outcome after intervention (float)
    unit : str
        Measurement unit wording, default "points".
    seed : Optional[int]
        Seed for reproducible template choice.
    templates : Optional[List[str]]
        Custom templates; defaults to TEMPLATES above.

    Returns
    -------
    str
        One formatted teacher-tone sentence.
    """
    if templates is None:
        templates = TEMPLATES
    if seed is not None:
        random.seed(seed)

    T_old = float(result["current_treatment"])
    T_new = float(result["required_treatment"])
    Y_old = float(result["current_outcome"])
    Y_new = float(result["achieved_outcome"])

    T_delta = _round_delta(T_new - T_old)
    Y_delta = _round_delta(Y_new - Y_old)

    T_change = _change_word_en(T_new, T_old)
    Y_change = _change_word_en(Y_new, Y_old)

    tpl = random.choice(templates)
    sentence = tpl.format(
        T=treatment_name,
        T_old=T_old,
        T_new=T_new,
        T_change_word=T_change,
        T_delta=T_delta,
        Y=outcome_name,
        Y_old=Y_old,
        Y_new=Y_new,
        Y_change_word=Y_change,
        Y_delta=Y_delta,
        unit=f" {unit}" if unit else ""  # if unit="", omit the space
    )

    # Small grammar polish for "stay the same to ..."
    sentence = sentence.replace("stay the same to", "stay the same at")
    # And for cases with zero delta: "increase by 0" -> "stay the same"
    if T_delta == 0:
        sentence = sentence.replace("increase by 0", "stay the same").replace("decrease by 0", "stay the same")
    if Y_delta == 0:
        sentence = sentence.replace("by 0", "with no change")

    return sentence

def render_teacher_feedback_batch(
    pairs: List[Dict[str, Union[str, float]]],
    unit: str = "points",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None
) -> List[str]:
    """
    Batch version. Each item requires:
      {
        "treatment_name": str,
        "outcome_name": str,
        "current_treatment": float,
        "required_treatment": float,
        "current_outcome": float,
        "achieved_outcome": float
      }
    """
    out = []
    for i, r in enumerate(pairs):
        s = render_teacher_feedback(
            treatment_name=str(r["treatment_name"]),
            outcome_name=str(r["outcome_name"]),
            result={
                "current_treatment": float(r["current_treatment"]),
                "required_treatment": float(r["required_treatment"]),
                "current_outcome": float(r["current_outcome"]),
                "achieved_outcome": float(r["achieved_outcome"]),
            },
            unit=unit,
            seed=(None if seed is None else seed + i),  # different pick per row
            templates=templates
        )
        out.append(s)
    return out

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Single example (your function's return dict)
    result_dict = {
        "current_treatment": 78,   # observed_value
        "current_outcome": 80,     # current_y
        "required_treatment": 85,  # required_t
        "achieved_outcome": 86     # achieved_y
    }
    print(render_teacher_feedback(
        treatment_name="Algebra",
        outcome_name="Mathematics",
        result=result_dict,
        unit="points",
        seed=42
    ))

    # Batch example with multiple parent treatments driving the same outcome
    rows = [
        {
            "treatment_name": "Algebra",
            "outcome_name": "Mathematics",
            "current_treatment": 78,
            "required_treatment": 85,
            "current_outcome": 80,
            "achieved_outcome": 86
        },
        {
            "treatment_name": "Geometry",
            "outcome_name": "Mathematics",
            "current_treatment": 82,
            "required_treatment": 79,
            "current_outcome": 80,
            "achieved_outcome": 76
        }
    ]
    for line in render_teacher_feedback_batch(rows, unit="points", seed=7):
        print(line)
