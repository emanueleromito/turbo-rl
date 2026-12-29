# LoRA and QLoRA

So far every weight of the model was trained. With LoRA the model stays frozen and a small
**adapter** is trained on top of it. That takes less memory, and there is less to copy after every
update and to send between GPUs.

Set this in `my_run.yaml`:

```yaml
model:
  lora: {enabled: true, rank: 32, alpha: 64}
```

`rank` is the size of the adapter. The model in `final/` has the adapter merged in, so you load it
like any other model.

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

Next: [choosing the problems](prompts.md).
