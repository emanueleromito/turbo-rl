import pytest
import yaml
from pydantic import ValidationError

from turbo_rl.config import Config, load_config

EXAMPLE = """
run: {name: example, seed: 0, steps: 200, output_dir: runs}
model:
  name: Qwen/Qwen3-0.6B
  dtype: bf16
  lora: {enabled: false, rank: 32, alpha: 64}
mode: strict
rollout:
  backend: vllm
  group_size: 8
  prompts_per_step: 32
  max_new_tokens: 1024
  temperature: 1.0
  over_request: 1.25
  long_queue: true
  straggler_stop: false
  engine_memory_fraction: 0.45
train:
  learning_rate: 1.0e-6
  clip_epsilon: 0.2
  tail_fill: true
  max_version_lag: 1
  is_weight_cap: 2.0
tasks:
  source: rlvr_taskgen
  languages: [en, it, de]
  held_out_tasks: []
  matched: false
  selector: off
rewards:
  guards: [answer_tag, format_bonus, min_working, drop_truncated]
  format_bonus: 0.1
  min_working_chars: 50
  timeout_seconds: 5
eval: {every_steps: 50, seeds_per_task: 100, benchmarks: []}
check: {agreement_samples: 64, agreement_max_gap: 0.02}
logging: {wandb: false}
cluster:
  launcher: local
  hosts_file: null
  controller_port: 5555
  checkpoint_every_steps: 50
"""


def test_doc_example_equals_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(EXAMPLE)
    assert load_config(p) == Config()


def test_round_trip(tmp_path):
    cfg = Config()
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg.model_dump()))
    assert load_config(p) == cfg


def test_selector_off_is_yaml_false(tmp_path):
    assert yaml.safe_load("selector: off") == {"selector": False}
    p = tmp_path / "c.yaml"
    p.write_text("tasks: {selector: off}")
    assert load_config(p).tasks.selector == "off"
    p.write_text("tasks: {selector: adaptive}")
    assert load_config(p).tasks.selector == "adaptive"


def test_over_request_default_by_mode():
    assert Config().rollout.over_request == 1.25
    assert Config(mode="carryover").rollout.over_request == 1.5
    explicit = Config.model_validate({"mode": "carryover", "rollout": {"over_request": 1.3}})
    assert explicit.rollout.over_request == 1.3


def test_matched_forces_the_selector_off():
    tasks = {"matched": True, "selector": "adaptive"}
    assert Config.model_validate({"tasks": tasks}).tasks.selector == "off"


def test_extra_keys_forbidden():
    with pytest.raises(ValidationError):
        Config.model_validate({"run": {"nope": 1}})
    with pytest.raises(ValidationError):
        Config.model_validate({"nope": 1})
