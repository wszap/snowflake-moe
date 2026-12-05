Step45: python step45.py rerun45; python archive_step45.py rerun45
Requires PyTorch CPU and NumPy. Use native forward, not legacy KV helpers.
Restore causal_bio_route from checkpoint route when loading.
Step44 fixed batches, 5 paired seeds, identical initialization hashes,
AdamW lr .002 betas (.9,.95) weight decay .01 clip 1. CE + original heal.
Primary: final test CE adaptive minus off. Reused split: exploratory.
rotated cyclically shifts signal coordinates by one, preserving norm;
trained models can adapt to rotation. Secondary frozen probes also include
constant gain .25 (not magnitude matched). Adaptive gain .25*(1+cos).
Local bank strictly past 8 positions, prefix mean frame, top 2 cosine
recall. No persistent memory or learned new parameters. Main mixture only;
downstream residuals can change indirectly due to altered hidden states.
Train rows: wall ns and CE, excluding validation/checkpoint. infer_ns:
25 native full forwards, 4x32, first 5 discarded. No KV caching.
Outputs pt: per-position CE and audit (logits, first layer parameter weights,
first layer residual weights). Summary CE differences: mean and unadjusted
paired t 95% interval across seeds. Timing: median across seeds.
