Extract over a fresh Step46 archive, then python step48.py rerun48.
No optimizer steps; all five weighted checkpoints frozen. Backward smoke test
followed by full reload. Split: unused non-overlapping Step44 test offsets,
same corpus (not story-deduplicated). Positions are zero-based.
Summary arrays: mean CE, demand minus comparator, paired t 95% lower/upper.
Primary: eligible positions 8..31 vs random; 10 draws averaged per seed.
eligible comparator = weighted at every position >=8, otherwise zero.
Random and demand select one per four positions, same recall and gain rule;
realized signal norms can differ. Trigger: cosine distance to prefix mean
above past mean + 0.5 past std, fallback at block end. Hard trigger.
PT contains per-position losses and masks (batch then layer, row, position).
JSON timing rows: round,mode,wall nanoseconds, native full 4x32 forward;
5 warmups + 40 interleaved repeats, medians within and across seeds.
Reads count candidate vectors, not physical memory traffic.
