CPU PyTorch + NumPy, run from ZIP root:
python step46.py rerun46
python check_split46.py rerun46
python archive_step46.py rerun46
Exploratory reuse of Step44 split, batches and seeds. Same initialization,
AdamW .002 (.9,.95), 300 steps of 4x32. No split or enzyme pools in main run.
off=no recall; adaptive=equal top-2; weighted=softmax of selected cosine
scores. Both use adaptive gain .25*(1+cos) and strictly past 8 slots.
Primary paired test CE weighted minus adaptive, 95% t interval across seeds.
Constant probe is equal recall plus fixed gain; not an isolated gain test.
Training rows [wall ns, CE]; validation every 20 steps. Times exclude scoring
and disk. Native 4x32 forward without KV cache; 25 runs, first 5 excluded.
Audit tuple: logits, actual parameter mixture, pre-top-k residual scores.
Split smoke data are separate: split_off/weighted use default event interval
500, so temporary events are missing in 8 steps. split_events_* use interval
2. Check rows: cell, expert count, max normalization gap, training, factors.
Smoke tests assess implementation, not predictive utility. Restore checkpoint
route explicitly. Corpus included for local reproducibility.
