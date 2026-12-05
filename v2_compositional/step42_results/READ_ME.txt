Step42 / CPU greedy generation on Step41 residual/shared models.
From wholecell-dev/v2_compositional, with PyTorch and NumPy installed:
  python step42.py rerun42
  python archive_step42.py rerun42
Original weights/config: ../step41_results relative to this results folder.
Updated weights, optimizer and CPU RNG: seed.pt. Protocol contains KJV batches
and vocabulary (0 unknown). Seeds 10-14 share two 32-character prompts.
Each phase has three cyclically counterbalanced runs per method. CPU kernels
are warmed. ns = cumulative wall time for the batch at each generated length,
including refresh, argmax and concatenation, excluding weight loading, training
and decoding. Full prefix recomputed, no attention KV cache. First = empty
cache before, stale pre-update cache after; warm = current keys. ms summaries
are medians across repetitions then seeds. Break-even = first length with
strictly lower median time at every remaining length through 64.
generated.jsonl: seed,phase,method,repeat,prompt index,prompt,completion.
Local perturbation: first coordinate of first key input in first cell +0.01
then restore, alternating. Timing: round, method (0 selective,1 full), ns.
Summary local: changed rows, selective ms, full ms (first 5 rounds excluded).
Cache validity assumes standard optimizer writes, fixed topology and no
concurrent mutation. No claims about text quality, training speed or GPU.
