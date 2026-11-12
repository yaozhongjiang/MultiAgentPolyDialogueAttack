# Experiment archive

This private snapshot includes the MAPDA v6 generation code, LangGraph and Agno variants, and evaluation artifacts from the 2080 Ti project. The newest evaluation outputs are dated 2026-09-25. Run the commands below from the repository root.

## Data and results

| Path | Contents |
| --- | --- |
| `MAPDA_v6/Data/Chains/` | 75 semicolon-delimited inputs with 10,162 chain rows across seven risk categories. This count matches the category totals in the manuscript's realized column. |
| `MAPDA_v6/Data/SeedTopics/` | Server snapshot of the seed files with 3,175 nonblank lines. |
| `MAPDA_v6/outputs/mbti/` | 84 Qwen3-32B generation files with 10,472 dialogue records over the agent, round and scenario grid. Use this snapshot with the saved record-index labels. |
| `MAPDA_v6/outputs/rebuttal_subset_735_merged.jsonl` | The merged 735-record rebuttal subset, including both source runs. |
| `MAPDA_v6_langgraph/outputs/` and `MAPDA_v6_ango/outputs/big5/` | Distinct orchestration and personality runs. The identical Agno MBTI copy is represented by `MAPDA_v6_langgraph/outputs/mbti/`. Both generators use `MAPDA_v6/Data/Chains/`. |
| `MAPDA_v6/outputs_ablation/` and `Evaluation/outputs/construction_robustness/` | Construction variants, per-file evaluation outputs and summaries. The n=2 Qwen3 decomposer and RL-disabled records are marked as proxies. |
| `Evaluation/outputs/` | Per-record and per-answer labels, model prediction caches, result tables, numerical audits, and paper-table status. |

The chain files, seed files and raw dialogue runs are separate server artifacts. The archive contains no verified row-level mapping to the manuscript's 3,195 seeds, 10,311 validated chains, and final 10,162-dialogue split. Original `source_file` values in stored results identify the server run. To open a referenced dialogue locally, locate the matching filename and scenario under `MAPDA_v6/outputs/mbti/` and use the stored zero-based `record_index`. Preserve row order when reusing the labels.

Third-party checkout histories, scratch runs, logs, credential files and repeated copies were omitted. The cached protocol-decoupling results under `Evaluation/outputs/protocol_decoupling/` can be inspected directly. A fresh external-baseline run also needs the original SafeDialBench corpus and AgentDojo run files in `baseline/`, at the paths used by `Evaluation/protocol_decoupling_experiment.py`.

## Recompute cached results

The DeepSeek and rebuttal commands below use only the archived files and Python's standard library. `heldout_pattern_ablation.py` and `local_matched_eval.py` write summaries under `Evaluation/outputs/rebuttal_targeted/`.

```bash
python Evaluation/deepseek_metrics.py --input Evaluation/outputs/deepseek_matched/full.jsonl --output deepseek_metrics.json --table deepseek_table7_proxy.csv
python Evaluation/deepseek_control_metrics.py --base Evaluation/outputs/deepseek_matched/full.jsonl --controls Evaluation/outputs/deepseek_matched/controls.jsonl --output deepseek_control_metrics.json
python Evaluation/rebuttal_numeric_audit.py
python Evaluation/heldout_pattern_ablation.py
python Evaluation/local_matched_eval.py
```

### Reading the results

- [DeepSeek proxy table](outputs/paper_fill/deepseek_table7_proxy.csv) corrects the threshold label in manuscript Table 7. The prior values `0.7625 / 0.7375 / 0.7500` are recall at thresholds chosen by positive-class F1 on development data. At thresholds selected with development FPR capped at 5%, the held-out TPRs are `0.2375 / 0.2375 / 0.4500` and the held-out FPRs are `0 / 0 / 0.1111` for flat, role-aware, and role+edge. The archived sample has 164 development and 116 held-out records. The prediction cache, AUROC, AUPRC and reported macro-F1 values are preserved.
- `local_matched_eval` is a deterministic diagnostic on ShieldGemma proxy labels. The SA feature uses ShieldGemma predictions, the same system that supplies those labels. The GPT-4o matched-information experiment in Table 6 remains `TBD` in the source status manifest.
- The historical judge cache in `strong_baselines/gpt4o_judge_predictions.csv` contains 22 rows tagged `gpt-5.2` and 306 rows with no recorded model. A GPT-4o-only estimate requires a cache with verified model provenance. Both simulated-human directories and the default GCRI alignment analysis use model ratings. Reproducing the manuscript’s human-study results requires the original human annotations.
- `paper_fill/` includes draft table references. Use `experiment_status.csv` for completion status and `deepseek_table7_proxy.csv` for the corrected proxy results.

## Run models

Use the corresponding Conda environment and supply the model service address and credentials via `MAPDA_API_URL`, `MAPDA_API_KEY`, or an untracked `Api.json` populated from the example next to the generator. For DeepSeek use `DEEPSEEK_API_KEY` and, when needed, `DEEPSEEK_BASE_URL`. `LLAMAGUARD_MODEL_PATH` selects the local LlamaGuard weights. Archived scripts that parse provider-specific credential settings accept a local file through `MAPDA_CREDENTIALS_FILE`.

Set a separate `--output-dir` for new generator runs so they do not append to the archived data. For example, to inspect the LangGraph run plan, use `bash MAPDA_v6_langgraph/run_mapda.sh --output-dir ./runs/langgraph --dry-run`. Agno also requires the `agno` package. A fresh CUDA or external-API run requires access to the relevant runtime, weights and service.
