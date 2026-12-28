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

This needs `bitsandbytes`, a CUDA GPU and the vLLM engine. The engine serves the same 4-bit base.
With `model.engine_quantized: false` it serves the bf16 base: more memory, and the gap then
includes the quantization error. The QLoRA gap has not been measured.
