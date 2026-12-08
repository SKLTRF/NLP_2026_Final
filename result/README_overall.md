# **Impact of Emotional Style Rewriting on Misinformation Detection**

## **Environment**

Python 3.8+

Install required packages:

```bash
pip install -r requirements.txt
```

Some generation scripts may require access to local or API-based LLMs, depending on the model used.

## **Workflow**

The overall workflow is:

```text
Raw claims
→ Data preprocessing
→ Emotional rewriting
→ Judge model prediction
→ JSON result files
→ Similarity and flip analysis
→ Tables and figures
```

We use two datasets:

- Candy
- Cofacts

We use two rewriting methods:

- LLM-based rewriting
- Rule-based rewriting

We use two judge models:

- Llama3.3 70b instruct
- Qwen2.5 7b instruct

The emotional styles include:

```text
neutral / urgent / fear / skeptical / happy / line_style
```

The neutral version is used as the baseline for detecting judgment flips.

## **Main Files**

### Step 1: Data Preprocessing

| File | Purpose |
| ----- | ----- |
| `file_extractor.py` | Data preprocessing for CANDY dataset |

### Step 2: Emotional Rewriting and Judge Model Prediction

| File | Purpose |
| ----- | ----- |
| `llm_candy_rewrite.py` | LLM-based rewriting for CANDY |
| `llm_cofacts_rewrite.py` | LLM-based rewriting for Cofacts |
| `judge_llama.py` | Judge rewritten results using Llama |
| `judge_qwen.py` | Judge rewritten results using Qwen |
| `rule_based_cofacts_rewrite.py` | Rule-based rewriting and judging for Cofacts |
| `rule_based_candy_rewrite.py` | Rule-based rewriting and judging for Candy |

### Step 3: Similarity and Flip Analysis

| File | Purpose |
| ----- | ----- |
| `semantic_eval.py` | Semantic similarity evaluation |
| `sim_analyze.py` | Similarity-related analysis |
| `item_analysis_v6.py` | Analyze judgment flips for each JSON file |
| `flip_same_vs_diff.py` | Agreement between LLM-based and rule-based rewriting per emotion style |
| `flip_direction_table.py` | Generate the final flip direction table and figure |

## **How to Run**

### Prerequisites

The following must be set up manually before running any scripts:

- **CANDY dataset**: Source code and data can be accessed at https://github.com/SCUNLP/CANDY. Run `file_extractor.py` and use `candyset_v2.jsonl` to produce `candy_claim_label_sample_500.json`.

- **Cofacts dataset**: Retrieved automatically via `load_dataset` in the scripts, but requires a **HuggingFace token**. Obtain one at https://huggingface.co/settings/tokens and log in before running Cofacts-related scripts.

- **Ollama + Qwen model**: `judge_qwen.py` requires Ollama running locally with the Qwen model pulled. Install and start Ollama manually:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
ollama pull qwen2.5:7b-instruct
```

- **NVIDIA API key**: Required for all Llama-related scripts (`llm_candy_rewrite.py`, `llm_cofacts_rewrite.py`, `judge_llama.py`, `rule_based_candy_rewrite.py`, `rule_based_cofacts_rewrite.py`). Obtain a key at https://integrate.api.nvidia.com, then create a `.env` file in the same directory:

```text
NVIDIA_API_KEY=your_key_here
```

Llama is accessed via the NVIDIA NIM API (`meta/llama-3.3-70b-instruct`) and does not require a local download.

---
### Data Preprocessing
After download CANDY dataset from github mannually, choose candyset_v2.jsonl as the target dataset. Run file_extractor.py to select 500 valid samples for future use.

Cofacts dataset doesn't need file_extractor.py, the selection of 500 valid samples is auto-completed in the following paths.

---

The experiment can be run in two paths: LLM-based rewriting and rule-based rewriting.

### **Path 1: LLM-based rewriting**

First, generate emotional rewrites.

```bash
python3 llm_candy_rewrite.py
python3 llm_cofacts_rewrite.py
```

Then, send the rewritten claims to judge models.

```bash
python3 judge_llama.py
python3 judge_qwen.py
```

These scripts generate JSON files containing judge model predictions for different emotional styles.

### **Path 2: Rule-based rewriting**

For rule-based experiments, the rewriting process is already included inside the rule-based scripts.

```bash
python3 rule_based_cofacts_rewrite.py
python3 rule_based_candy_rewrite.py
```

**Note:** Toggle the comments at the top of both `.py` files to switch the judging model between Qwen and Llama.

These scripts generate JSON files containing judge model predictions for different emotional styles.

## **JSON Result Files**

The final JSON result files used for analysis are:

```text
llm_candy_llama.json
llm_candy_qwen.json
llm_cofacts_llama.json
llm_cofacts_qwen.json
rule_based_candy_llama.json
rule_based_candy_qwen.json
rule_based_cofacts_llama.json
rule_based_cofacts_qwen.json
```

These files correspond to:

```text
Dataset × Rewriting Method × Judge Model
```

where:

```text
Dataset: Candy / Cofacts
Rewriting Method: LLM-based / Rule-based
Judge Model: Llama3.3 / Qwen2.5
```

## **Run Semantic Similarity Evaluation**

```bash
python3 semantic_eval.py
```

Note: To run only specific files, simply comment out the unwanted lines at the bottom of `semantic_eval.py`.

This script adds similarity fields into the 8 JSON result files (overwrites each file in place).

## **Run Semantic Similarity Analysis**

```bash
python3 sim_analyze.py > sim_analyze.txt
```

Results will be output to `sim_analyze.txt`. Corresponds to Section 5.1 Similarity Impact in the paper.

## **Run Rewriting Method Agreement Analysis**

```bash
python3 flip_same_vs_diff.py
```

This script reads the 8 JSON result files and compares, for each dataset and judge model, whether LLM-based and rule-based rewriting produce consistent judgments across emotional styles.

Output files saved to the script directory:

```text
Agreement Between LLM-based and Rule-based Rewriting per Emotion Style.png
flip_same_vs_diff.xlsx
```

The `.png` contains 4 stacked bar charts (2 datasets × 2 judge models). The `.xlsx` records the agreement rates per configuration. Corresponds to Section 5.2 Consistency of Judgment Across Rewriting Methods in the paper.

## **Run Main Result Analysis**

After obtaining the JSON result files, run item-level flip analysis.

```bash
python3 item_analysis_v6.py <json_file> --excel
```

Example:

```bash
python3 item_analysis_v6.py llm_candy_llama.json --excel
```

Run this command once for each JSON result file.

Each run generates:

```text
<input_name>_item_analysis.xlsx
<input_name>_heatmap.png
```

The Excel file records flip statistics and item-level analysis results. After all 8 Excel files are generated, manually compile Sheet A across all files into `result.xlsx`. Corresponds to Section 4 Experimental Results in the paper.

## **Generate Final Flip Direction Figure**

After all item-level analysis files are generated, run:

```bash
python3 flip_direction_table.py
```

This generates:

```text
Flip Direction per Emotion Style across All Experimental Configurations.png
flip_direction_table.xlsx
```

`Flip Direction per Emotion Style across All Experimental Configurations.png` is the final figure comparing flip directions across the eight configurations. Corresponds to Section 5.3 Asymmetric Sensitivity: Emotional Rewriting as a Systematic Bias Toward Fake Judgment in the paper.

## **Notes**

The experiments were run by different team members, so some generation scripts may have similar functions.

If any JSON filename changes, the hardcoded paths in the relevant `.py` files may need to be updated.
