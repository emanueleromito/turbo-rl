"""vLLM 0.35.0 engine, in-process and co-located with the trainer (as TRL 1.20.0 colocate mode).

Source read for each call (vLLM 0.35.0 sdist, TRL 1.20.0 wheel):
- `LLM(..., distributed_executor_backend="external_launcher")`: TRL `generation/vllm_generation.py`
  `_init_vllm`. That backend forces `VLLM_ENABLE_V1_MULTIPROCESSING=0` (vllm `config/parallel.py`),
  so the engine core runs in this process and the model can be reached in GPU memory.
- `llm.enqueue(prompts, params, use_tqdm=False) -> list[str]`: vllm `entrypoints/llm.py`; it sets
  `output_kind=FINAL_ONLY` and adds the requests without running them
  (`entrypoints/common/offline.py` `_add_request`). The ids it returns are internal,
  "`<external>`-<8 random chars>" (`v1/engine/input_processor.py` `assign_request_id`), while
  `RequestOutput.request_id` is the external one (`v1/engine/output_processor.py`), so requests
  are keyed by the external id.
- `busy_slots`: `llm_engine.engine_core` is an `InprocClient` (multiprocessing off) whose
  `engine_core.scheduler.running` lists the requests holding a decode slot
  (`v1/engine/core_client.py`, `v1/core/sched/scheduler.py`).
- `llm.llm_engine.step()` / `abort_request(ids)`: vllm `v1/engine/llm_engine.py`; external ids abort
  every internal request mapped to them (`v1/engine/output_processor.py` `abort_requests`).
- Partial output of a cancelled request: `llm_engine.output_processor.request_states[internal id]`
  collects tokens, log-probabilities and text after every step; `make_request_output` with
  `FinishReason.ABORT` returns them, as vLLM's own `abort_requests` does for its async engine
  (`v1/engine/output_processor.py`).
- `SamplingParams(logprobs=0)` returns the logprob of the sampled token only; `top_k=0` and
  `top_p=1.0` disable truncation (vllm `sampling_params.py`). Read as in TRL `extract_logprobs`.
- Weight copy: `llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(...)`
  then `llm.reset_prefix_cache()`: TRL `sync_weights`. `driver_worker` is a `WorkerWrapperBase`
  that forwards attributes to the worker (vllm `v1/worker/worker_base.py` `__getattr__`).
- `progress`: `scheduler.requests` maps internal ids to the unfinished requests
  (`v1/core/sched/scheduler.py`); `Request.num_output_tokens` (`v1/request.py`).
- LoRA: `LoRARequest(name, int_id, path)` (`lora/request.py`) names an adapter directory in peft's
  format (`lora/peft_helper.py`, `lora/lora_model.py`); there is no public in-memory loading.
  `llm_engine.add_lora(request)` / `remove_lora(int_id)`: `v1/engine/llm_engine.py`; an int id
  cannot be used again for another path. At most `max_loras` adapters run in one batch and
  `max_lora_rank` takes fixed values only (`config/lora.py`). Prefix-cache keys include the
  adapter's name and path (`v1/core/kv_cache_utils.py`), so versions never share cached blocks.
The internal paths above are named in `engine/vllm_compat.py` and probed when the engine starts.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import itertools
import json
import math
import os
import socket
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field

from turbo_rl.engine import vllm_compat as compat
from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem

DTYPES = {"bf16": "bfloat16", "fp16": "float16"}
LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)  # vllm `config/lora.py` MaxLoRARanks
_FINISH = {"stop": "stop", "length": "length", "abort": "cancelled"}


def sample_seed(seed: int, index: int) -> int:
    """Seed of sample `index` in a group with seed `seed`: deterministic, 63-bit."""
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


def max_slots_for(rollout) -> int:
    """Concurrent sequences: every sample of the over-requested prompts of one step."""
    return math.ceil(rollout.prompts_per_step * rollout.over_request) * rollout.group_size


def lora_kwargs(cfg) -> dict:
    """`LLM` arguments to serve the newest adapter beside the older ones still in use."""
    n = cfg.train.max_version_lag + 1
    return dict(enable_lora=True, max_loras=n, max_cpu_loras=n,
                max_lora_rank=min(r for r in LORA_RANKS if r >= cfg.model.lora.rank))


def quantization_kwargs(cfg) -> dict:
    """`LLM` arguments for a 4-bit base: the same NF4 base the trainer holds under QLoRA, unless
    `model.engine_quantized` is false (then the engine serves the unquantized base)."""
    if cfg.model.quantize == "none" or not cfg.model.engine_quantized:
        return {}
    return {"quantization": "bitsandbytes"}


def speculative_kwargs(rollout) -> dict:
    """`LLM` arguments for n-gram speculative decoding (vllm `config/speculative.py`; the n-gram
    window defaults to 5 tokens in `v1/worker/gpu/spec_decode/ngram/config.py`). vLLM's drafter
    matches the request's own prompt and output only, not other rollouts."""
    k = rollout.speculative_ngram_tokens
    if not k:
        return {}
    return {"speculative_config": {"method": "ngram", "num_speculative_tokens": k}}


def write_adapter(path: str, lora, tensors: dict) -> None:
    """Save adapter tensors (peft names) as the directory vLLM reads."""
    from safetensors.torch import save_file

    modules = sorted({n.split(".lora_")[0].rsplit(".", 1)[-1] for n in tensors})
    save_file({n: t.contiguous().cpu() for n, t in tensors.items()},
              os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"peft_type": "LORA", "r": lora.rank, "lora_alpha": lora.alpha,
                   "target_modules": modules, "bias": "none"}, f)


def to_rollout(problem: Problem, group_id: int, version: int, completion) -> Rollout:
    """Convert a vLLM `CompletionOutput` (fields per vllm `outputs.py`) into a Rollout."""
    reason = _FINISH.get(completion.finish_reason)
    if reason is None:
        raise RuntimeError(f"unexpected vLLM finish_reason {completion.finish_reason!r}")
    token_ids = list(completion.token_ids)
    if completion.logprobs is None:
        logprobs = []
    else:  # one dict per position: token id -> Logprob; the sampled token is always present
        logprobs = [float(pos[tok].logprob) for tok, pos in zip(token_ids, completion.logprobs)]
    if len(logprobs) != len(token_ids):
        raise RuntimeError("vLLM returned a logprob count different from the token count")
    return Rollout(problem, group_id, token_ids, logprobs, completion.text, version, reason,
                   in_loss=bool(token_ids))


def _resolve(group: _Group) -> None:
    if not group.future.done():
        group.future.set_result(group.results)


def _set_dist_env() -> None:
    # external_launcher reads torch.distributed env:// variables (vllm `v1/executor/
    # uniproc_executor.py` ExecutorWithExternalLauncher); TRL sets the same ones for one process.
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(s.getsockname()[1])


@dataclass
class _Group:
    gid: int
    problem: Problem
    version: int
    future: asyncio.Future
    results: list = field(default_factory=list)
    pending: int = 0
    ids: list[str] = field(default_factory=list)  # internal request ids, once enqueued


class VLLMEngine:
    """The `vllm` backend: a vLLM engine in the trainer's own process, on the same GPU."""

    def __init__(self, cfg, tokenizer) -> None:
        from vllm import LLM

        compat.check_version()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.max_slots = max_slots_for(cfg.rollout)
        _set_dist_env()
        kwargs = dict(
            model=cfg.model.name,
            revision=cfg.model.revision,
            dtype=DTYPES[cfg.model.dtype],
            seed=cfg.run.seed,
            tensor_parallel_size=1,
            gpu_memory_utilization=cfg.rollout.engine_memory_fraction,
            max_num_seqs=self.max_slots,
            enable_prefix_caching=True,
            logprobs_mode="processed_logprobs",  # as TRL; equals raw at temperature 1
            distributed_executor_backend="external_launcher",
            enable_extensible_kv_cache=False,  # TRL: it caps torch's allocator for the trainer
        )
        if cfg.model.max_model_len:
            kwargs["max_model_len"] = cfg.model.max_model_len
        if cfg.model.lora.enabled:
            kwargs |= lora_kwargs(cfg)
        kwargs |= quantization_kwargs(cfg)
        if "quantization" in kwargs and not importlib.util.find_spec("vllm_bnb_plugin"):
            raise RuntimeError("vLLM serves a 4-bit base only with vllm-bnb-plugin: install "
                               "turbo-rl[qlora], or set model.engine_quantized: false")
        kwargs |= speculative_kwargs(cfg.rollout)
        self._llm = LLM(**kwargs)
        compat.probe(self._llm, full_weights=not cfg.model.lora.enabled)
        # version -> (LoRARequest, its directory); version 0 is the base model, no adapter
        self._adapters: dict[int, tuple] = {0: (None, None)}
        self._lora_ids = itertools.count(1)
        self._version = 0
        self._step_lock = threading.Lock()  # one of: engine step, weight or adapter change
        self._adds: deque = deque()  # (group, prompts, params), applied in the step thread
        self._aborts: deque = deque()  # cancelled groups, aborted in the step thread
        self._groups: dict[int, _Group] = {}
        self._requests: dict[str, tuple[_Group, int]] = {}  # external id -> (group, index)
        self._reset_pending = False
        self._loop_task: asyncio.Task | None = None
        self._failure: Exception | None = None  # vLLM's state is unusable after a failed step

    # -- Engine protocol ---------------------------------------------------------------------

    async def generate(
        self,
        problem: Problem,
        n: int,
        group_id: int,
        seed: int,
        greedy: bool = False,
        max_new_tokens: int | None = None,
    ) -> list[Rollout]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        from turbo_rl.engine.prompting import encode_prompt

        if self._failure is not None:
            raise RuntimeError("the vLLM engine failed earlier") from self._failure
        if group_id in self._groups:
            raise ValueError(f"group {group_id} is already generating")
        prompt = TokensPrompt(prompt_token_ids=encode_prompt(
            self.tokenizer, problem, self.cfg.model.thinking))
        r = self.cfg.rollout
        params = [
            SamplingParams(
                n=1,
                temperature=0.0 if greedy else r.temperature,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                max_tokens=max_new_tokens or r.max_new_tokens,
                logprobs=0,
                seed=sample_seed(seed, i),
            )
            for i in range(n)
        ]
        future = asyncio.get_running_loop().create_future()
        group = _Group(group_id, problem, self._version, future, [None] * n, n)
        self._groups[group_id] = group
        prompts = [dict(prompt) for _ in range(n)]  # n requests, one shared prefix
        self._adds.append((group, prompts, params))
        self._ensure_loop()
        return await future

    def cancel(self, group_id: int) -> None:
        group = self._groups.pop(group_id, None)
        if group is not None:  # its partial output is read between two engine steps
            self._aborts.append(group)

    def busy_slots(self) -> int:
        return len(compat.get(self._llm, "scheduler").running)

    def progress(self, group_id: int) -> list[tuple[int, bool]] | None:
        group = self._groups.get(group_id)
        if group is None:
            return None
        requests = compat.get(self._llm, "scheduler").requests
        out = []
        for i, res in enumerate(group.results):
            req = requests.get(group.ids[i]) if group.ids else None
            if res is not None:
                out.append((len(res.token_ids), True))
            else:
                out.append((req.num_output_tokens if req else 0, False))
        return out

    def load_weights(self, version: int, weights) -> None:
        if self.cfg.model.lora.enabled:
            self._load_adapter(version, dict(weights))
            return
        model = compat.get(self._llm, "model")
        with self._step_lock:
            for name, tensor in weights:
                # TRL `_fix_param_name_to_vllm`: drop the gradient-checkpointing wrapper prefix
                name = name.replace("_checkpoint_wrapped_module.", "")
                model.load_weights([(name, tensor)])
            self._version = version
            self._reset_pending = not self._llm.reset_prefix_cache()

    def _load_adapter(self, version: int, tensors: dict) -> None:
        from vllm.lora.request import LoRARequest

        self.unload_version(version)  # there only if these weights replace the same version's
        path = tempfile.TemporaryDirectory(prefix="turbo-rl-adapter-",
                                           dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        write_adapter(path.name, self.cfg.model.lora, tensors)
        request = LoRARequest(f"v{version}", next(self._lora_ids), path.name)
        with self._step_lock:
            self._llm.llm_engine.add_lora(request)
            self._adapters[version] = (request, path)
            self._version = version

    def unload_version(self, version: int) -> None:
        """Nothing to do for full fine-tuning: there is one set of weights."""
        if not self.cfg.model.lora.enabled:
            return
        with self._step_lock:
            self._abort_cancelled()  # cancelled groups may still be decoding on this adapter
            request, path = self._adapters.pop(version, (None, None))
            if request is not None:
                self._llm.llm_engine.remove_lora(request.lora_int_id)
                path.cleanup()

    # -- step loop ---------------------------------------------------------------------------

    def _ensure_loop(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.get_running_loop().create_task(self._run())

    async def _run(self) -> None:
        try:
            await self._drain()
        except BaseException as exc:  # fail every waiting group instead of hanging it
            if isinstance(exc, Exception):
                self._failure = exc
            for group in [*self._groups.values(), *self._aborts]:
                if not group.future.done():
                    group.future.set_exception(exc)
            self._groups.clear()
            self._aborts.clear()
            raise

    async def _drain(self) -> None:
        while self._groups or self._requests or self._adds or self._aborts:
            for group in await asyncio.to_thread(self._tick):
                if self._groups.get(group.gid) is group:  # else cancelled meanwhile
                    del self._groups[group.gid]
                    _resolve(group)

    def _partial(self, group: _Group, index: int) -> Rollout:
        """What an unfinished request has produced so far; nothing if it was never enqueued."""
        from vllm.v1.engine import FinishReason

        if not group.ids:
            return Rollout(group.problem, group.gid, [], [], "", group.version, "cancelled",
                           in_loss=False)
        state = compat.get(self._llm, "request_states")[group.ids[index]]
        out = state.make_request_output([], None, FinishReason.ABORT, None)
        return to_rollout(group.problem, group.gid, group.version, out.outputs[0])

    def _abort_cancelled(self) -> None:
        while self._aborts:
            group = self._aborts[0]
            for i, res in enumerate(group.results):
                if res is None:
                    group.results[i] = self._partial(group, i)
            ids = [rid for rid, key in self._requests.items() if key[0] is group]
            for rid in ids:
                del self._requests[rid]
            if ids:
                self._llm.llm_engine.abort_request(ids)
            self._aborts.popleft()
            group.future.get_loop().call_soon_threadsafe(_resolve, group)

    def _tick(self) -> list[_Group]:
        """Apply adds and aborts, run one engine step, return the groups it completed."""
        engine = self._llm.llm_engine
        with self._step_lock:
            while self._adds:
                group, prompts, params = self._adds.popleft()
                if self._groups.get(group.gid) is not group:  # cancelled before it was added
                    continue
                lora = {}
                if self.cfg.model.lora.enabled:
                    lora["lora_request"] = self._adapters[group.version][0]
                ids = group.ids = self._llm.enqueue(prompts, params, use_tqdm=False, **lora)
                for i, rid in enumerate(ids):  # internal id -> external id (see top)
                    self._requests[compat.external_id(rid)] = (group, i)
            self._abort_cancelled()
            if self._reset_pending and not self._requests:
                self._reset_pending = not self._llm.reset_prefix_cache()
            if not engine.has_unfinished_requests():
                return []
            complete = []
            for out in engine.step():
                key = self._requests.pop(out.request_id, None) if out.finished else None
                if key is None:
                    continue
                group, index = key
                group.results[index] = to_rollout(group.problem, group.gid, group.version,
                                                  out.outputs[0])
                group.pending -= 1
                if group.pending == 0:
                    complete.append(group)
            return complete
