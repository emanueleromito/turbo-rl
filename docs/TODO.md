# To do

- [ ] W&B logging. `logging.wandb` currently raises `NotImplementedError`.
- [ ] A fallback for carry-over when serving two adapters at once slows the engine by more than
      15%: drain the old answers before loading the new adapter. `tests/test_gpu.py` measures the
      slowdown, but the fallback itself isn't written.
- [ ] An option to train on zero-variance groups, so turbo-rl can be compared with trainers that
      don't skip them.
- [ ] Moving requests between engines mid-decode, and speculative decoding with an n-gram drafter
      built from recent rollouts, if they turn out to be worth it.
- [ ] A run on two real machines, to test the multi-machine path outside the simulated test.
