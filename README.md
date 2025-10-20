# 🚀 **Al-Deira Algorithm: Causal Analysis Workflow**

**Version:** 1.0  
**Project Tracker:** [Google Drive](https://docs.google.com/spreadsheets/d/1WZD1CvsF7w6AkQGNrrtUDYwMw5NyvZxo/edit?usp=sharing&ouid=109610012826813702759&rtpof=true&sd=true)  
**Status:** ✅ **RESEARCH READY — FULL PIPELINE IMPLEMENTED**  
**Architecture:** 🏗️ **MODULAR PYTHON PIPELINE**

The **Al-Deira Algorithm** is a modular pipeline for **causal discovery**, **personalized intervention generation**, and **counterfactual simulation** in educational data.  
It supports research and applied analysis, offering reproducible workflows with domain-aware causal reasoning, missing data handling, and flexible integration for multiple datasets.

---

## 🌟 **Core Capabilities**
- **Flexible Causal Discovery:** Supports GES, RLCD, MVGES, and related algorithms  
- **Domain-Aware Learning:** Integrates prior knowledge constraints into causal graph estimation  
- **Personalized Recommendations:** Generates individualized, evidence-based student insights  
- **Counterfactual Simulation:** Enables “what-if” analysis for hypothetical interventions  
- **End-to-End Pipeline:** From raw Excel uploads to actionable reports  
- **Scalable Execution:** Supports both per-student and batch-level processing  

---

## ⚙️ **Environment Setup**

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate aldeira
```

Set `PYTHONPATH`:

```bash
# macOS
export PYTHONPATH="$PYTHONPATH:/Users/ambersun/Documents/GitHub/Al-Deira-Algorithm/modules"

# Windows
set PYTHONPATH=%PYTHONPATH%;E:\GitHub\Al-Deira-Algorithm\modules
```

---

## 📁 **Data Structure & Assumptions**

All datasets and intermediate files follow a unified directory layout.

- **Raw Data Input:**
  ```
  ./dataset/template/kbza/upload
  ```

- **Processed Data Output:**
  ```
  ./dataset/template/kbza/
  ```

- **Generated Outputs (after preprocessing):**
  - `individual/` — One CSV per student  
  - `group/grade/` — Aggregated data by grade  
  - `group/coarse/` — Aggregated data by coarse grouping  
  - `json/` — Metadata mappings (e.g., student-to-grade, student-to-coarse)

**Sample Student IDs (for testing):**

| Grade | KG1 | KG2 | G1 | G2 | G3 | G4 | G5 |
|--------|-----|-----|----|----|----|----|----|
| ID     |100244|100152|100177|100179|100011|100094|100009|

| Grade | G6 | G7 | G8 | G9 | G10 | G11 | G12 |
|--------|----|----|----|----|-----|-----|-----|
| ID     |100117|100209|100076|100001|100215|100083|100148|

---

## 🧭 **Pipeline Overview**

Each module in the Al-Deira pipeline is independent yet interconnected.  
You can execute the pipeline **step-by-step** or via **batch automation**.

---

### **Step 0: Data Preprocessing**

**Purpose:** Transform uploaded Excel files into structured, analysis-ready CSVs and metadata.  
**Inputs:** Excel files in `./dataset/template/kbza/upload`  
**Outputs:**  
- `individual/` per-student data  
- `group/grade/` aggregated by grade  
- `group/coarse/` aggregated by coarse group  
- `json/` metadata mappings  

**Command:**
```bash
python -m modules.database.student_centric_merge_kbza --iteration=<iteration>/kbza
```

---

## 🔍 **Causal Discovery Module**

### **Step 1: Causal Discovery**

**Purpose:** Learn causal structures from processed student datasets.  
**Inputs:** Preprocessed CSVs from Step 0  
**Outputs:**  
- `.dot` causal graph files  
- Variable lists used in the graph  

**Batch by Grade:**
```bash
python -m modules.module1_causal_graph.run_grade --grade=g2 --methods=init_mvges
```

**Run all grades:**
```bash
bash modules/module1_causal_graph/run_all.sh
```

---

### **Step 2: Personalized Suggestions**

**Purpose:** Identify key causal factors and recommend student-specific interventions.  
**Inputs:** Causal graph and metadata from Step 1  
**Outputs:**  
- JSON files containing:
  - Suggested interventions  
  - Causal factor importance  

**Path:**
```
./result/kbza/suggestions
```

**Command:**
```bash
python -m modules.module2_personalized_suggestion.main --iteration=<iteration> --student_id=<student_id>
```

Batch mode:
```bash
python -m modules.module2_personalized_suggestion.run_platform
```

---

### **Step 3: Future Path Simulator**

**Purpose:** Simulate counterfactual scenarios (“what if this variable changes?”).  
**Inputs:** Suggestions from Step 2 and causal model outputs  
**Outputs:** JSON files with:
- Modified variables  
- Predicted new outcomes  
- Estimated causal impact  

**Path:**
```
./result/kbza/future_path_simulator
```

**Command Examples:**
```bash
# Catalog info
python -m modules.module3_counterfactual_machine.quantile_main --mode catalog --student_id=100004

# Forward simulation
python -m modules.module3_counterfactual_machine.quantile_main --mode forward --student_id=100004 --targets "Academics:English_Language_2324_Term2=80;SEWellbeing:GL_PASS_Preparedness_for_learning_2324=90"
```

---

### **Step 4: Actual Performance Guidance**

**Purpose:** Translate real-world performance data into personalized improvement strategies.  
**Inputs:** Observed performance metrics and causal insights from earlier steps.  
**Outputs:** Actionable student-level reports showing strengths, weaknesses, and growth areas.

**Command:**
```bash
python -m modules.module4_actual_performance.main --student_id=<student_id> --dataset="kbza" --iteration=<iteration>
```

Batch mode:
```bash
python -m modules.module4_actual_performance.run_platform
```

---

### **Step 5: My Child Performance Guidance**

**Purpose:** Generate parent-facing reports explaining performance analytics in an accessible format.  
**Inputs:** Step 4 results (student guidance data).  
**Outputs:** “My Child” reports including performance trends and at-home support recommendations.

**Command:**
```bash
python -m modules.module5_my_child_performance.main --student_id=<student_id> --dataset="kbza" --iteration=<iteration>
```

Batch mode:
```bash
python -m modules.module5_my_child_performance.run_platform
```

---

### **Step 6: Action Center Guidance**

**Purpose:** Consolidate student-level guidance into dashboards for educators and administrators.  
**Inputs:** Aggregated outputs from Steps 4 and 5.  
**Outputs:** Centralized dashboards and group-level intervention summaries.

**Command:**
```bash
python -m modules.module6_action_center.main --student_id=<student_id> --dataset="kbza" --iteration=<iteration>
```

Batch mode:
```bash
python -m modules.module6_action_center.run_platform
```

---

## 📌 **Notes & Dependencies**
- All relative paths assume:
  ```
  ./dataset/{iteration}/
  ```
- Steps 2–4 depend on outputs from Step 1.  
- Batch scripts support full-grade or full-school runs.  
- Replace `<student_id>` and `<iteration>` as needed.

---

## 📂 **Module Overview**

| Module | Description |
|---------|-------------|
| `database/` | Data preprocessing (Excel → CSV + metadata) |
| `module1_causal_graph/` | Causal discovery (RLCD, MVGES, etc.) |
| `module2_personalized_suggestion/` | Personalized intervention generation |
| `module3_counterfactual_machine/` | Counterfactual simulations |
| `module4_actual_performance/` | Real performance guidance |
| `module5_my_child_performance/` | Parent-facing report generation |
| `module6_action_center/` | Aggregated dashboards for educators |

---

## ✅ **Example Full Workflow**
```bash
# 1. Preprocess raw data
python -m modules.database.student_centric_merge_kbza --iteration=<iteration>/kbza

# 2. Causal discovery
python -m modules.module1_causal_graph.main_rlcd --student_id=100004 --iteration=<iteration>

# 3. Personalized suggestions
python -m modules.module2_personalized_suggestion.main --student_id=100004 --iteration=<iteration>

# 4. Counterfactual simulation
python -m modules.module3_counterfactual_machine.main --student_id=100004 --iteration=<iteration>

# 5. Actual performance analysis
python -m modules.module4_actual_performance.main --student_id=100004 --iteration=<iteration>

# 6. Parent & educator guidance
python -m modules.module5_my_child_performance.main --student_id=100004 --iteration=<iteration>
```

---

## 🔧 **Troubleshooting**
| Issue | Possible Cause | Recommended Fix |
|--------|----------------|----------------|
| Graph not generated | Input CSV inconsistent | Recheck Step 0 preprocessing output |
| Missing dependencies | OS-specific packages | Clean `environment.yml` and reinstall |
| CUDA/GPU errors | Driver mismatch | Match CUDA/cuDNN version with your PyTorch build |

---

<div align="center">

**📊 Modular Causal Analysis | 🧠 Personalized Educational Insights | 🔍 Counterfactual Reasoning**

</div>
