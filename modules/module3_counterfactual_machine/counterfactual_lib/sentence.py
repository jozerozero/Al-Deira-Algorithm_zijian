import numpy as np
import pandas as pd
import networkx as nx
# from dowhy import gcm
from pathlib import Path
# from dowhy.gcm.ml import SklearnRegressionModel
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
from typing import Dict, List, Union, Optional
import os
import re
import tqdm
tqdm.tqdm = lambda *args, **kwargs: args[0] 


csv_path = Path("./result/kbza/metadata/column_mappings.csv")
df = pd.read_csv(csv_path)

    # 构造字典：key 是 Feature_in_Dot，value 是 Feature_in_Short
mapping_dict = dict(zip(df["Feature_in_Dot"], df["Feature_in_Short"]))

# TEMPLATES = [
#     "If your {T} moves from {T_old}{unit} to {T_new}<i>{unit} ({T_change_word} by {T_delta}{unit}), your {Y} is likely to {Y_change_word} to {Y_new}{unit}.",
#     "Improving your {T} from {T_old}{unit} to {T_new}{unit} could help raise your {Y} to {Y_new}{unit}.",
#     "If your performance in {T} drops from {T_old}{unit} to {T_new}{unit}, your {Y} may also {Y_change_word} to {Y_new}{unit}.",
#     "When you adjust your {T} to {T_new}{unit}, it often leads to your {Y} changing to about {Y_new}{unit}.",
#     "By raising {T} from {T_old}{unit} to {T_new}{unit}, you can expect your {Y} to {Y_change_word} by {Y_delta}{unit}.",
#     "A decrease in {T} (from {T_old}{unit} to {T_new}{unit}) tends to cause {Y} to {Y_change_word} as well.",
#     "Your {Y} result of {Y_new}{unit} can be partly explained by your change in {T} from {T_old}{unit} to {T_new}{unit}.",
#     "If you work on improving {T}, moving from {T_old}{unit} to {T_new}{unit}, we often see {Y} improve to around {Y_new}{unit}.",
#     "Raising {T} to {T_new}{unit} may have a positive effect on {Y}, bringing it closer to {Y_new}{unit}.",
#     "Lowering {T} from {T_old}{unit} to {T_new}{unit} can lead to a drop in {Y} to {Y_new}{unit}.",
#     "Once your {T} reaches {T_new}{unit}, we can expect your {Y} to {Y_change_word} to {Y_new}{unit}.",
#     "Improving {T} by {T_delta}{unit} might support your {Y} going up to {Y_new}{unit}.",
#     "If your {T} performance weakens (from {T_old}{unit} to {T_new}{unit}), your {Y} could also be affected, moving to {Y_new}{unit}.",
#     "When your {T} changes, it can directly influence {Y} — as seen in your move from {Y_old}{unit} to {Y_new}{unit}.",
#     "A higher {T} score, such as {T_new}{unit}, often correlates with a better {Y} result, like {Y_new}{unit}.",
#     "Working on {T} and bringing it to {T_new}{unit} could be a good way to help your {Y} reach {Y_new}{unit}.",
#     "If your {T} falls from {T_old}{unit} to {T_new}{unit}, it might cause your {Y} to {Y_change_word} to {Y_new}{unit}.",
#     "Your change in {T} ({T_old}{unit} → {T_new}{unit}) has likely contributed to the change in {Y} ({Y_old}{unit} → {Y_new}{unit}).",
#     "When your {T} improves, your {Y} tends to improve as well — in this case, from {Y_old}{unit} to {Y_new}{unit}.",
#     "Keeping your {T} strong at around {T_new}{unit} can help maintain or even improve your {Y} to {Y_new}{unit}."
# ]

# If Aa hd been 7 points, B would have been 7.8 points, placing it in the top 5%.


TEMPLATES_WITH_RANK = [
    # "<i>{Y}</i> would have been <i>{Y_new}{unit}</i>, in the Top <i>{rank_text2}</i> percentile (as targeted), if <i>{T}</i> had been <i>{T_new}{unit}</i>, placing in the Top <i>{rank_text1}</i> percentile",
    "<i>{Y}</i> would have been <i>{Y_new}{unit}</i>, in the top {rank_text2}% (as targeted), if <i>{T}</i> had been <i>{T_new}{unit}</i>, placing it in the top <i>{rank_text1}</i>%"
    # "If your {T} moves from {T_old}{unit} to {T_new}{unit} ({T_change_word} by {T_delta}{unit}), your {Y} is likely to {Y_change_word} to {Y_new}{unit}, exceeding {rank_text} of students in {Y}.",
    # "Improving your {T} from {T_old}{unit} to {T_new}{unit} could help raise your {Y} to {Y_new}{unit}, surpassing {rank_text} of peers in {Y}.",
    # "If your performance in {T} drops from {T_old}{unit} to {T_new}{unit}, your {Y} may also {Y_change_word} to {Y_new}{unit}, still ahead of {rank_text} of classmates in {Y}.",
    # "When you adjust your {T} to {T_new}{unit}, it often leads to your {Y} changing to about {Y_new}{unit}, outperforming {rank_text} of students in {Y}.",
    # "By raising {T} from {T_old}{unit} to {T_new}{unit}, you can expect your {Y} to {Y_change_word} by {Y_delta}{unit}, placing you above {rank_text} of peers in {Y}.",
    # "A decrease in {T} (from {T_old}{unit} to {T_new}{unit}) tends to cause {Y} to {Y_change_word} as well, yet remaining better than {rank_text} of students in {Y}.",
    # "Your {Y} result of {Y_new}{unit} can be partly explained by your change in {T} from {T_old}{unit} to {T_new}{unit}, ranking above {rank_text} of classmates in {Y}.",
    # "If you work on improving {T}, moving from {T_old}{unit} to {T_new}{unit}, we often see {Y} improve to around {Y_new}{unit}, outscoring {rank_text} of students in {Y}.",
    # "Raising {T} to {T_new}{unit} may have a positive effect on {Y}, bringing it closer to {Y_new}{unit}, above {rank_text} of peers in {Y}.",
    # "Lowering {T} from {T_old}{unit} to {T_new}{unit} can lead to a drop in {Y} to {Y_new}{unit}, yet still ahead of roughly {rank_text} of classmates in {Y}.",
    # "Once your {T} reaches {T_new}{unit}, we can expect your {Y} to {Y_change_word} to {Y_new}{unit}, performing better than {rank_text} of students in {Y}.",
    # "Improving {T} by {T_delta}{unit} might support your {Y} going up to {Y_new}{unit}, placing you above approximately {rank_text} of peers in {Y}.",
    # "If your {T} performance weakens (from {T_old}{unit} to {T_new}{unit}), your {Y} could also be affected, moving to {Y_new}{unit}, still surpassing about {rank_text} of students in {Y}.",
    # "When your {T} changes, it can directly influence {Y} — as seen in your move from {Y_old}{unit} to {Y_new}{unit}, outperforming roughly {rank_text} of classmates in {Y}.",
    # "A higher {T} score, such as {T_new}{unit}, often correlates with a better {Y} result, like {Y_new}{unit}, ahead of {rank_text} of peers in {Y}.",
    # "Working on {T} and bringing it to {T_new}{unit} could be a good way to help your {Y} reach {Y_new}{unit}, better than {rank_text} of students in {Y}.",
    # "If your {T} falls from {T_old}{unit} to {T_new}{unit}, it might cause your {Y} to {Y_change_word} to {Y_new}{unit}, still ranking above {rank_text} of peers in {Y}.",
    # "Your change in {T} ({T_old}{unit} → {T_new}{unit}) has likely contributed to the change in {Y} ({Y_old}{unit} → {Y_new}{unit}), placing you above {rank_text} of classmates in {Y}.",
    # "When your {T} improves, your {Y} tends to improve as well — in this case, from {Y_old}{unit} to {Y_new}{unit}, outpacing {rank_text} of students in {Y}.",
    # "Keeping your {T} strong at around {T_new}{unit} can help maintain or even improve your {Y} to {Y_new}{unit}, staying above {rank_text} of peers in {Y}."
]



# COUNTERFACTUAL_TEMPLATES_SIMPLE = [
#     "If your {B} were set to {B_new}{unit}, your {C} would likely be {C_new}{unit}.",
#     "Had your {B} been {B_new}{unit}, your {C} could have been {C_new}{unit}.",
#     "If you reached {B} = {B_new}{unit}, we would expect {C} to be about {C_new}{unit}.",
#     "Changing your {B} to {B_new}{unit} would result in {C} at around {C_new}{unit}.",
#     "If {B} improved to {B_new}{unit}, your {C} might reach {C_new}{unit}.",
#     "Had {B} been adjusted to {B_new}{unit}, your {C} would probably be {C_new}{unit}.",
#     "If we set {B} to {B_new}{unit}, your {C} might rise to {C_new}{unit}.",
#     "A change in {B} to {B_new}{unit} would likely bring {C} to {C_new}{unit}.",
#     "If {B} had been {B_new}{unit}, the outcome for {C} would have been {C_new}{unit}.",
#     "Adjusting {B} to {B_new}{unit} would move {C} to {C_new}{unit}.",
#     "With {B} at {B_new}{unit}, we would expect {C} to be approximately {C_new}{unit}.",
#     "If {B} were reduced to {B_new}{unit}, {C} might be {C_new}{unit}.",
#     "Had you reached {B} = {B_new}{unit}, your {C} would likely be {C_new}{unit}.",
#     "If {B} had been {B_new}{unit}, the predicted value for {C} would have been {C_new}{unit}.",
#     "Changing {B} to {B_new}{unit} would have set {C} to {C_new}{unit}.",
#     "If {B} were adjusted upward to {B_new}{unit}, {C} would likely be {C_new}{unit}.",
#     "A hypothetical change of {B} to {B_new}{unit} would bring {C} to {C_new}{unit}.",
#     "If {B} had been {B_new}{unit} instead, {C} could have reached {C_new}{unit}.",
#     "Setting {B} to {B_new}{unit} would make {C} {C_new}{unit}.",
#     "If {B} were fixed at {B_new}{unit}, {C} would settle at {C_new}{unit}."
# ]
# If something have been xxx, other varaibles would not have been changed because there are not effects of xxx (xxx does not cause any other variable).

# B would have been 87 points, in the top 5% (as targeted), if A had been 90 points, placing in the top 10%
COUNTERFACTUAL_TEMPLATES_SIMPLE_EN_TEACHER = [
    # "If <i>{B}</i> had been <i>{B_new}{unit}</i>, <i>{C}</i> would have been <i>{C_new}{unit}</i>, placing it in the Top <i>{rank_text}</i> percentile",
    "If <i>{B}</i> had been <i>{B_new}{unit}</i>, <i>{C}</i> would have been <i>{C_new}{unit}</i>, which would place it in the top <i>{rank_text}</i>%"
    # "{B} would have been {B_new}{unit}, in the top {rank_text1} (as targeted), if {C} had been {C_new}{unit}, placing in the top {rank_text2}",
    # "Adjusting {B} to {B_new}{unit} would likely result in {C} being {C_new}{unit}, scoring higher than {rank_text} of students in {C}.",
    # "If {B} were raised to {B_new}{unit}, {C} would be about {C_new}{unit}, meaning the student scores higher than {rank_text} of peers in {C}.",
    # "Setting {B} at {B_new}{unit} would put {C} around {C_new}{unit}, surpassing {rank_text} of classmates in {C}.",
    # "With {B} at {B_new}{unit}, {C} is expected to land near {C_new}{unit}, performing better than {rank_text} of students in {C}.",
    # "If {B} reached {B_new}{unit}, {C} would likely be {C_new}{unit}, outperforming {rank_text} of peers in {C}.",
    # "Bringing {B} to {B_new}{unit} would place {C} near {C_new}{unit}, ahead of {rank_text} of students in {C}.",
    # "Increasing {B} to {B_new}{unit} would see {C} at about {C_new}{unit}, ranking above {rank_text} of classmates in {C}.",
    # "Tuning {B} to {B_new}{unit} would yield {C} ≈ {C_new}{unit}, better than {rank_text} of peers in {C}.",
    # "If {B} improved to {B_new}{unit}, {C} should reach {C_new}{unit}, putting the student ahead of {rank_text} of students in {C}.",
    # "Setting {B} to {B_new}{unit} would likely make {C} about {C_new}{unit}, higher than {rank_text} of peers in {C}.",
    # "Once {B} is {B_new}{unit}, {C} should stabilize near {C_new}{unit}, performing better than {rank_text} of students in {C}.",
    # "With {B} adjusted to {B_new}{unit}, {C} would hover around {C_new}{unit}, surpassing {rank_text} of classmates in {C}.",
    # "If {B} were set at {B_new}{unit}, {C} would likely settle at {C_new}{unit}, ahead of {rank_text} of peers in {C}.",
    # "Moving {B} to {B_new}{unit} would bring {C} to roughly {C_new}{unit}, better than {rank_text} of students in {C}.",
    # "Raising {B} toward {B_new}{unit} would make {C} about {C_new}{unit}, above {rank_text} of classmates in {C}.",
    # "Shifting {B} to {B_new}{unit} would put {C} near {C_new}{unit}, outperforming {rank_text} of peers in {C}.",
    # "If {B} climbed to {B_new}{unit}, {C} would be around {C_new}{unit}, surpassing {rank_text} of students in {C}.",
    # "Setting {B} consistently at {B_new}{unit} would keep {C} near {C_new}{unit}, ranking higher than {rank_text} of classmates in {C}.",
    # "Adjusting {B} upward to {B_new}{unit} would likely see {C} at {C_new}{unit}, ahead of {rank_text} of peers in {C}.",
    # "If {B} reached {B_new}{unit}, {C} would approximate {C_new}{unit}, performing better than {rank_text} of students in {C}."
]


def remove_parentheses(text: str) -> str:
    """
    删除字符串中所有括号及其中的内容（包括圆括号本身）
    """
    return re.sub(r"\([^)]*\)", "", text).strip()


def _round_delta(d: float) -> Union[int, float]:
    """Neat rounding: cast to int if very close; otherwise keep few decimals."""
    return int(d) if abs(d - int(d)) < 1e-9 else round(d, 4)

def _round2(x: float) -> Union[int, float]:
    """Round to 2 decimal places, drop .0 if integer."""
    val = np.round(x, 2)
    return int(val) if abs(val - int(val)) < 1e-9 else val

def _change_word_en(new: float, old: float) -> str:
    if new > old:
        return "increase"
    elif new < old:
        return "decrease"
    else:
        return "stay the same"


# def render_teacher_feedback(
#     treatment_name: str,
#     outcome_name: str,
#     result: Dict[str, float],
#     unit: str = "points",
#     seed: Optional[int] = None,
#     templates: Optional[List[str]] = None,
#     rank = None
# ) -> str:
#     """
#     Generate one teacher-tone English sentence given a single result dict.

#     Parameters
#     ----------
#     treatment_name : str
#         Name of the treatment (parent node), e.g., "Algebra".
#     outcome_name : str
#         Name of the outcome (child node), e.g., "Mathematics".
#     result : dict
#         Must contain keys:
#             - "current_treatment": observed_value of treatment (float)
#             - "required_treatment": target treatment value (float)
#             - "current_outcome"  : current outcome value (float)
#             - "achieved_outcome" : outcome after intervention (float)
#     unit : str
#         Measurement unit wording, default "points".
#     seed : Optional[int]
#         Seed for reproducible template choice.
#     templates : Optional[List[str]]
#         Custom templates; defaults to TEMPLATES above.

#     Returns
#     -------
#     str
#         One formatted teacher-tone sentence.
#     """
#     if templates is None:
#         templates = TEMPLATES
#     if seed is not None:
#         random.seed(seed)

#     T_old = float(result["current_treatment"])
#     T_new = float(result["required_treatment"])
#     Y_old = float(result["current_outcome"])
#     Y_new = float(result["achieved_outcome"])

#     T_delta = _round_delta(T_new - T_old)
#     Y_delta = _round_delta(Y_new - Y_old)

#     T_change = _change_word_en(T_new, T_old)
#     Y_change = _change_word_en(Y_new, Y_old)

#     tpl = random.choice(templates)
#     sentence = tpl.format(
#         T=treatment_name,
#         T_old=T_old,
#         T_new=T_new,
#         T_change_word=T_change,
#         T_delta=T_delta,
#         Y=outcome_name,
#         Y_old=Y_old,
#         Y_new=Y_new,
#         Y_change_word=Y_change,
#         Y_delta=Y_delta,
#         unit=f" {unit}" if unit else ""  # if unit="", omit the space
#     )

#     # Small grammar polish for "stay the same to ..."
#     sentence = sentence.replace("stay the same to", "stay the same at")
#     # And for cases with zero delta: "increase by 0" -> "stay the same"
#     if T_delta == 0:
#         sentence = sentence.replace("increase by 0", "stay the same").replace("decrease by 0", "stay the same")
#     if Y_delta == 0:
#         sentence = sentence.replace("by 0", "with no change")

#     return sentence

def render_teacher_feedback(
    treatment_name: str,
    outcome_name: str,
    result: Dict[str, float],
    unit: str = "",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None,
    rank1: Optional[float] = None,
    rank2: Optional[float] = None  # ← 新增：百分位（0~100）
) -> str:
    """
    Generate one teacher-tone English sentence given a single result dict.
    If `rank` is provided (0~100), the sentence will include a clause like:
    'exceeding XX.XX% of students'.
    """
    # "{T} would have been {T_new}{unit}, in the top {rank_text1} (as targeted), if {Y} had been {Y_new}{unit}, placing in the top {rank_text2}",
    # 1) 选择模板集：传了 rank 就默认用带 {rank_text} 的模板；否则用原模板
    if templates is None:
        templates = TEMPLATES_WITH_RANK #if rank is not None else TEMPLATES
    if seed is not None:
        random.seed(seed)

    # 2) 取数值
    T_old = float(result["current_treatment"])
    T_new = float(result["required_treatment"])
    Y_old = float(result["current_outcome"])
    Y_new = float(result["achieved_outcome"])

    T_delta = _round_delta(T_new - T_old)
    Y_delta = _round_delta(Y_new - Y_old)

    T_change = _change_word_en(T_new, T_old)
    Y_change = _change_word_en(Y_new, Y_old)

    # 3) 处理 rank → rank_text（截断到[5,90]并保留两位小数）
    # rank_text1 = ""
    # if rank1 is not None:
    #     try:
    #         rv = round(min(max(float(rank1), 5.0), 90.0), 2)
    #         rank_text = f"{rv:.2f}%"
    #     except Exception:
    #         # 解析失败就留空，但不影响主句生成
    #         rank_text = ""

    rank_text1 = str(round(rank1))
    rank_text2 = str(round(rank2))

    # 4) 渲染
    tpl = random.choice(templates)
    sentence = tpl.format(
        T=treatment_name,
        # T_old=_round2(T_old),
        T_new=_round2(T_new),
        # T_change_word=T_change,
        # T_delta=_round2(T_delta),
        Y=outcome_name,
        # Y_old=_round2(Y_old),
        Y_new=_round2(Y_new),
        # Y_change_word=Y_change,
        # Y_delta=_round2(Y_delta),
        unit=f" {unit}" if unit else "",
        rank_text1=rank_text1, rank_text2=rank_text2  # ← 即使模板不用也不会报错（多余键被忽略）
    )

    # 5) 细节打磨
    sentence = sentence.replace("stay the same to", "stay the same at")
    if T_delta == 0:
        sentence = sentence.replace("increase by 0", "stay the same").replace("decrease by 0", "stay the same")
    if Y_delta == 0:
        sentence = sentence.replace("by 0", "with no change")

    # # 如果 rank_text 为空而模板里出现了多余逗号/空格，可做一次轻量清理（可选）
    # if not rank_text:
    #     sentence = sentence.replace(", ,", ",").replace("  ", " ").rstrip(", ")

    return sentence



def generate_simple_counterfactual_sentence(
    treatment_new: float,
    outcome_new: float,
    treatment_name: str,
    outcome_name: str,
    unit: str = " point",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None, 
    rank = None,
    language: str = "zh",  # "zh" 或 "en"
) -> str:
    """
    生成给老师看的、包含排名信息（若提供）的简洁反事实句子。
    - 默认中文模版，单位默认“分”。
    - rank 支持多种输入形式（见 _format_rank）。
    - 若未给 rank，则自动省略排名描述。
    - 若 templates 传入，则优先使用自定义模版（需包含 {rank_text} 占位符或由函数自动注入空串）。
    """
    if treatment_name in mapping_dict.keys():
        treatment_name = mapping_dict[treatment_name]
    else:
        treatment_name = treatment_name
            
    if outcome_name in mapping_dict.keys():
        outcome_name = mapping_dict[outcome_name]
    else:
        outcome_name = outcome_name

    treatment_name = remove_parentheses(treatment_name)
    outcome_name = remove_parentheses(outcome_name)

    if seed is not None:
        random.seed(seed)
    # "If {B} had been {B_new}{unit}, {C} would have been {C_new}{unit}, placing it in the top {rank_text}",
    # 选择模版集合：优先用传入的；否则按语言选择默认集合
    if templates is None:
        templates = COUNTERFACTUAL_TEMPLATES_SIMPLE_EN_TEACHER

    tpl = random.choice(templates)
    rank_text = str(rank)

    # unit 统一前置空格逻辑（若为空则不加空格）
    unit_str = f"{unit}" if (unit is not None and len(str(unit).strip()) > 0) else ""

    try:
        sentence = tpl.format(
            B=treatment_name,
            B_new=_round2(treatment_new),
            C=outcome_name,
            C_new=_round2(outcome_new),
            unit=unit_str,
            rank_text=("" if rank_text == "" else f"{rank_text}")  # 直接拼接（模版已带顿号/标点）
        )
    except Exception:
        sentence = "The data is missing."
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
        if r["error"] is not None:
            out.append(r["error"])
        else:
            if str(r["treatment_name"]) in mapping_dict.keys():
                treatment_name = mapping_dict[str(r["treatment_name"])]
            else:
                treatment_name = str(r["treatment_name"])
            
            if str(r["outcome_name"]) in mapping_dict.keys():
                outcome_name = mapping_dict[str(r["outcome_name"])]
            else:
                outcome_name = str(r["outcome_name"])

            treatment_name = remove_parentheses(treatment_name)
            outcome_name = remove_parentheses(outcome_name)

            s = render_teacher_feedback(
                treatment_name=treatment_name,
                outcome_name=outcome_name,
                result={
                    "current_treatment": float(r["current_treatment"]),
                    "required_treatment": float(r["required_treatment"]),
                    "current_outcome": float(r["current_outcome"]),
                    "achieved_outcome": float(r["achieved_outcome"]),
                },
                unit=unit,
                seed=(None if seed is None else seed + i),  # different pick per row
                templates=templates, rank1=r["rank1"], rank2=r["rank2"]
            )
            out.append(s)
    return out


# self.COLUMN_MAPPING_CSV = Path("./result/kbza/metadata/column_mappings.csv")
