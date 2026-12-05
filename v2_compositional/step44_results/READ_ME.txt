From the ZIP root, with CPU PyTorch and NumPy:
python step44.py rerun44
python check_step44.py rerun44
python archive_step44.py rerun44

Exploratory local benchmark. All three arms use shared FFN and identical
attention and embedding initialization. Expert arms also share fixed top-4
residual buffers and the original heal penalty. Output mixes all 16 low-rank
expert outputs; this is not a sparse dispatcher. Dense replaces the whole
cell with a parameter-matched SiLU FFN plus common head; buffers differ.
AdamW .002, betas .9/.95, weight decay .01, global clip 1. No BioUpdate.
Token IDs: 0 unknown, 1-based chars in protocol. Split by position, not
deduplicated by story. data*.pt contains ordered examples and offsets.
Training records [wall ns, CE], history [step,cumulative train ns,val CE].
Training time excludes evaluation, sampling and checkpoint I/O. First hit
at a scheduled evaluation <=2.50; no interpolation. Separate test CE.
Inference: four prefixes of 16 characters, 16 greedy steps, cold caches,
rotating arm order by seed. Six repeats, discard first; cumulative ns and
IDs retained. Cached/full logits saved on identical prefixes. Checkpoints
also store model, optimizer, RNG and per-position test CE.
Summary: mean CE/steps; median seconds and ms. Paired 95% t intervals
across seeds, unadjusted. No tuning or equal-FLOP claim. Local corpus
included for reproducibility; check license before redistribution.
