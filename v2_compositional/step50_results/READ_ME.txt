From ZIP root: python step50.py rerun50 (CPU PyTorch and NumPy).
No fitting. Frozen Step46 weights, Step49 coefficients and threshold.
512 new test offsets in the same corpus; not deduplicated by story.
Primary: optional minus forced CE on positions 8..31. Final layer only.
Random controls are exact offline expectations conditional on the read count
in each sequence or on its active blocks, not deployable online policies.
Gain = off minus all CE. Differences: mean and unadjusted paired t 95%
interval across five seeds. CE in nats/character. Raw PT: CE, masks, scores.
JSON timings: round, mode, CPU wall ns including hook and selection; full
4x32 forward, no KV, 5 warmups then 60 interleaved measurements per mode.
Medians within then across seeds. Corpus included for local reproduction.
