# Overview

These guides follow one training run. It starts as a small example you can launch right after
installing. Each part then explains one idea and adds it to the same config file, `my_run.yaml`. At
the end you have [a full run](full-run.md) that uses all of it.

Read them in order the first time. Later, each page also works on its own.

1. **Getting started.** Install, launch a run, and see what happens inside one training step.
2. **Your tasks.** Replace the example problems with yours, and decide how answers are scored.
3. **Learning.** How scores become a weight update, how to train only an adapter, and how to spend
   time on the problems that teach something.
4. **Speed.** Find out what the GPUs are doing, and stop waiting for slow answers.
5. **Long runs.** Follow a run, survive a crash, change settings while it trains, and use more
   machines.
6. **Everything together.** One config with all the pieces, and how to check it.

## GRPO in short

The model gets a prompt and writes several answers to it: a **group**. A program scores each one.
Answers that score above their group's average become more likely, answers below it less likely.
Then the updated model writes the next answers.

So there are two jobs: writing answers and updating weights. In turbo-rl every GPU does both. It
holds a vLLM engine that writes and a PyTorch trainer that updates, and the new weights are copied
from one to the other on the same card.
