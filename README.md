# PCG-Evaluation-SLR
Extraction dataset, codebook, and statistical analysis scripts — Evaluation techniques for procedural puzzle generators: A systematic literature review

This repository contains the anonymized supplementary material for a systematic literature review on evaluation techniques for puzzle level generators available at https://doi.org/10.1016/j.entcom.2026.101292.



## Contents:



- extraction_dataset.xlsx: the full extraction dataset (General Information, Metrics, and Algorithms sheets) used for the review's quantitative and inferential analyses.



- metrics_codebook.xlsx: the codebook documenting how each extracted metric name was normalized, categorized, and assigned to evaluation dimensions, including the coding rules applied.



- statistical_hypothesis_tests.py: the Python script implementing the full statistical pipeline (chi-squared/Fisher's exact/Monte Carlo tests, Benjamini-Hochberg correction, Kruskal-Wallis tests, and sensitivity analysis) used to produce the results reported in the manuscript.



- effect_size_classification_and_ci.py: the Python script computing bootstrap confidence intervals and effect-size classifications (Cramer's V / Tschuprow's T) for the significant associations identified.
