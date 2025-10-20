import json

def update_results(template, subject, sentence):
    if template is None:
        template = json.loads("module3_counterfactual_machine/counterfactual_lib/json_format.json")
    
    results_section = template["results"].get(subject, None)
    if results_section is None:
        print(f"科目 {subject} 不存在！")
        return template
    
    target_variable = results_section.get("target_variable", None)
    if target_variable is None:
        print(f"科目 {subject} 没有目标变量！")
        return template
    
    for key, value in target_variable.items():
        
        # 将新的 actions_to_be_taken 更新到相应位置
        value["actions_to_be_taken"] = sentence
    
    return template
