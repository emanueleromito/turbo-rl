# LoRA and QLoRA

```yaml
model:
  lora: {enabled: true, rank: 32, alpha: 64}
```

Without `lora`, all weights are trained. LoRA sends only adapter gradients between GPUs and
syncs only the adapter into the engine. The final model in `final/` has the adapter merged.

## QLoRA

```yaml
model:
  quantize: nf4
  lora: {enabled: true}
```

This needs a CUDA GPU, the vLLM engine and the `qlora` extra (`.[qlora]`: `bitsandbytes` and
`vllm-bnb-plugin`, which vLLM 0.35 needs to serve a 4-bit base). The engine serves the same 4-bit base.
With `model.engine_quantized: false` it serves the unquantized base: more memory, and the gap then
includes the quantization error.

!!! warning "The agreement check fails with QLoRA"
    On Qwen3-0.6B-Base in fp16 the gap was 0.0765 nats with the 4-bit engine and 0.398 with the
    unquantized one (`tests/test_gpu.py`), against a limit of 0.02. So a QLoRA run stops at the
    start with the default settings. The cause of the 0.0765 is not known. To go on anyway, set
    `loss.mismatch: correct` or `warn`; what that does to training has not been measured.
