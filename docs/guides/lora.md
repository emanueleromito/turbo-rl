# LoRA and QLoRA

So far every weight of the model was trained. With LoRA the model stays frozen and a small
**adapter** is trained on top of it. That takes less memory, and there is less to copy after every
update and to send between GPUs.

Set this in `my_run.yaml`:

```yaml
model:
  lora: {enabled: true, rank: 32, alpha: 64}
```

`rank` is the size of the adapter. At the end of the run, `final/` holds:

- the model with the adapter merged in, which you load like any other model;
- the tokenizer;
- `adapter/`, the adapter alone in peft's format. Its `adapter_config.json` names the base model and
  its revision (empty if you did not set `model.revision`).

LoRA has one more use here. The engine can hold two adapters at once, so answers can finish on the
old weights while new ones start on the new weights. [Carry-over mode](carry-over.md) builds on
that.

## QLoRA

QLoRA also stores the frozen model in 4 bits, for models that would not fit otherwise.

```yaml
model:
  quantize: nf4
  lora: {enabled: true}
```

!!! warning "Experimental"
    QLoRA does not pass the [agreement check](agreement.md) yet, so with the default settings the
    run stops at the start ([details](../limits.md#enginetrainer-agreement)). `loss.mismatch: correct` or
    `warn` lets it go on; what that does to training has not been measured.

It needs a CUDA GPU, the vLLM engine and the `qlora` extra (`uv pip install -e ".[qlora]"`:
`bitsandbytes`, and `vllm-bnb-plugin`, which vLLM 0.35 needs to serve a 4-bit model).

The trainer loads the base in NF4 with double quantization, and computes in `model.dtype`. The
engine serves the same 4-bit base, so the agreement check compares like with like. With
`model.engine_quantized: false` it serves the unquantized base. That takes more memory, and the gap
then includes the quantization error.

Under QLoRA, `final/` holds only `adapter/` and the tokenizer. There is no merged model, because
merging into 4-bit weights would round them. Load the base model in NF4 as above and put the adapter
on it with peft's `PeftModel.from_pretrained`. `turbo-rl eval` uses the vLLM engine and serves the
adapter on the same base as training did: 4-bit, or unquantized with
`model.engine_quantized: false`. Saving and loading with real 4-bit weights has [not been tested](../limits.md#not-measured).

Next: [choosing the problems](prompts.md).
