# Evaluating QLoRA for Text-to-SQL on Unseen Databases

This notebook asks a simple question: **does a small QLoRA adaptation help Qwen2.5-Coder-1.5B-Instruct generate executable SQLite queries for databases it did not train on?** The model receives a database schema and a natural-language question, then generates one SQL query.

The strongest verified result is **51.0% execution accuracy** for QLoRA with a schema-only prompt on a fixed 200-example evaluation subset. That is 4.0 percentage points above the strongest untuned run and 10.0 points above the untuned schema-only run. Execution accuracy means that the generated SQL returns the same rows as the reference SQL, after sorting rows and comparing values as strings.

## Results

| Setup | Execution accuracy | SQL error rate | Join accuracy | Aggregation accuracy |
|---|---:|---:|---:|---:|
| Untuned, schema only | 41.0% | 35.5% | 19.8% | 50.9% |
| Untuned, three examples | 47.0% | 33.5% | 21.9% | 49.1% |
| QLoRA, schema only | **51.0%** | **31.0%** | 20.8% | **54.3%** |
| QLoRA, three examples | 49.5% | 32.0% | **22.9%** | 51.7% |

The three worked examples helped the untuned model by 6.0 points. For the adapted model, the schema-only prompt scored 1.5 points higher than the three-example prompt. Join accuracy was the weakest measured category in every run.

These are scores on the project’s **200-example evaluation subset**, not a full Spider benchmark score.

## Experiment design

- **Base model:** [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- **Dataset:** [xlangai/spider](https://huggingface.co/datasets/xlangai/spider), with the original [Spider project](https://yale-lily.github.io/spider) as background
- **Training:** 3,000 examples, one epoch, 4-bit NF4 quantization, rank-8 LoRA, alpha 16, dropout 0.05
- **Optimization:** learning rate 2e-4, per-device batch size 1, gradient accumulation 8, gradient checkpointing, paged AdamW 8-bit, FP16
- **Seed:** 42
- **Prompt variants:** schema only, or schema plus three fixed worked examples from the training data
- **Generation:** greedy decoding (`do_sample=False`), `max_new_tokens=128`
- **Evaluation:** 200 examples from the public validation split; each query is run against its matching read-only SQLite database

The notebook creates 140 database IDs from the loaded training split, assigns every fifth sorted ID to a held-out validation set (28 IDs), and trains on the remaining 112 IDs. It then uses the first 200 examples from the public validation split as the final evaluation subset. I checked the available Spider files: the public validation examples use database IDs disjoint from the training split, so “unseen databases” is supported for this evaluation subset. The QLoRA trainer’s held-out validation data is a separate 300-example slice used for evaluation during training; the notebook does not select a best checkpoint from it.

## A verified qualitative example

The notebook’s final live example uses a small `college_club.db` created in the notebook. For the question **“Which students are members of the Robotics club?”**, the reloaded QLoRA adapter generated:

```sql
SELECT T1.name FROM members AS T1
JOIN memberships AS T2 ON T1.member_id = T2.member_id
JOIN clubs AS T3 ON T2.club_id = T3.club_id
WHERE T3.club_name = 'Robotics'
```

Returned rows:

```text
Asha
Ravi
```

This verifies a working multi-table join on the notebook’s synthetic database. It is not part of the 200-example Spider score.

The archived Spider previews contain truncated text. The original run did not save complete per-question predictions. The notebook now saves them on fresh evaluations.

## Hardware and memory note

The recorded GPU was an **NVIDIA GeForce RTX 4050 Laptop GPU**. The notebook reports **6.03 GiB peak allocated VRAM** after resetting CUDA peak-memory statistics during QLoRA training. 


## Streamlit demo

From the project folder, run the following command with the CUDA Python installation and Streamlit 1.66.0.

```powershell
py -3.14 -m streamlit run app.py --server.address localhost
```

Open the local URL printed in the terminal. Click an example or type a question and select **Generate SQL and run**. The first query loads the model. Subsequent queries reuse it. Close the notebook kernel first if GPU memory is limited.

## Run locally

Open [the notebook](./text_to_sql_qlora_experiment.ipynb) with **Spider QLoRA (CUDA)**. The parent AI virtual environment has CPU-only PyTorch. The working kernel uses Python 3.14, PyTorch 2.13.0+cu130, Transformers 5.24.1, PEFT 0.22.0, Accelerate 1.16.0, bitsandbytes 0.50.2, pandas 3.0.3 and Datasets 5.1.0.

Run All checks all 200 reference queries, shows the recorded results, loads the adapter and runs the demo. Edit the last question to try another query. Restart the kernel before switching modes or starting a separate demo process to free GPU memory.

From PowerShell in this directory, try the standalone demo with

```powershell
py -3.14 demo.py
py -3.14 demo.py "Which students are members of the Drama club?"
```

The model sees three tables for members, clubs and memberships. The demo runs a single generated query on an in-memory SQLite database with writes disabled and displays up to 100 rows. Check the generated SQL for correctness.

## Repeat the experiment

- Set `REEVALUATE = True` in the first cell to regenerate all four sets of predictions using the saved adapter.
- Set `RETRAIN = True` to train a separate adapter and repeat the evaluation. This can take hours. Fresh runs reuse `results/rerun/` and leave the original scores and weights intact.
- Local data lives under `spider_data/` with two Arrow splits and an extracted `spider_data/` subfolder containing `tables.json` and `database/`. The Qwen base model uses the local Hugging Face cache. For a new machine, set `HF_HUB_OFFLINE=0` before launching and supply the Spider SQLite files and saved adapter.
- [Recorded metrics](results/metrics.csv) and the two preview CSVs come from the executed parent notebook. [Training losses](results/training.csv) come from `spider_qlora_checkpoints/checkpoint-375/trainer_state.json`. The final weights in `spider_qlora_adapter/` match checkpoint 375.
