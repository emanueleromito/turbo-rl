# Logging backends

```yaml
logging:
  wandb: true                 # needs .[wandb]
  wandb_project: turbo-rl
  tensorboard: true           # needs .[tensorboard]; files under <run_dir>/tensorboard
  mlflow: true                # needs .[mlflow]
  gpu_peak_tflops: 312        # optional: your GPU's peak, to log MFU
```

The value 312 above is only an example; use your GPU's datasheet number for its dtype. A resumed
run continues the same W&B and MLflow runs.
