# Reproducing Self-Refine

Use Python 3.11, the repository installation instructions, a Great Lakes A40 allocation and authorized Hugging Face access to the Llama checkpoint. Prepare the frozen PopQA and TruthfulQA splits at the path in configs/great_lakes_a40.yaml and verify them before running. Use the same frozen split manifest as the baselines; matching counts alone do not guarantee identical examples.

The following commands reconstruct the run from the recovered adapter and configuration. Run verification on the login node and the evaluation loops inside a scheduled GPU job, from the repository root. These are reproduction commands, not recovered copies of the original Slurm scripts.

```bash
CFG=configs/great_lakes_a40.yaml
python -m halluc_eval --config "$CFG" verify-splits

for dataset in popqa truthfulqa; do
    python -m halluc_eval --config "$CFG" evaluate --adapter methods/baseline_greedy.py --dataset "$dataset" --split test --final
    python -m halluc_eval --config "$CFG" evaluate --adapter methods/self_refine.py --dataset "$dataset" --split test --final
    python -m halluc_eval --config "$CFG" report --adapters greedy,self_refine --datasets "$dataset" --split test --final
done
```

The archived Great Lakes runs were 411536 (PopQA, 2,000 examples) and 411537 (TruthfulQA, 327 examples), both completed with exit code 0. The cluster copy did not have Git metadata, and Slurm no longer returned the original job scripts. The recovered configuration pins the model, both dataset sources, both TruthfulQA judges, the seed and decoding settings.

The archived PopQA scores are 28.80% accuracy, 37.65% hallucination, and 33.55% abstention. The report's revised abstention figures were computed separately. To verify the final table, rescore the saved predictions of all methods using the same frozen scorer revision and configuration; a run using the original refusal-regex-v1 does not verify the revised table. Do not regenerate the answers just to change the abstention rule.
