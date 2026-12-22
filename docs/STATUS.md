# Status

Updated 2026-12-22.

All of the design is implemented: the profiler (`turbo-rl profile`), the synchronous loop on a
single GPU with task adapters, reward guards, the vLLM and transformers engines, the GRPO loss,
the agreement check and evaluation, then strict-mode scheduling (over-request, long queue and tail
fill), multi-GPU training with DDP across one or more machines (launcher, ZeroMQ messaging,
checkpoints and `--resume`), carry-over mode with several LoRA adapters served at once, and the
adaptive prompt selector.

The CPU test suite covers this, including a simulated two-machine run and a resume from a
checkpoint. The GPU tests in `tests/test_gpu.py` need a CUDA machine and are run on Modal.

Three things are not implemented: W&B logging (setting `logging.wandb: true` raises), speculative
decoding, and moving requests between engines in the middle of decoding.

The multi-machine path has only been exercised by the simulated test so far, never on two real
machines.
