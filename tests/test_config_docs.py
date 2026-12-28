"""docs/reference/config.md's key tables must match scripts/gen_config_docs.py's output."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_config_docs",
                                                  ROOT / "scripts" / "gen_config_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_md_tables_up_to_date():
    gen = _gen()
    doc = (ROOT / "docs" / "reference" / "config.md").read_text(encoding="utf-8")
    assert gen.generated_block(doc) == gen.tables(), (
        "docs/reference/config.md is out of date: run python scripts/gen_config_docs.py --write")


def test_every_key_is_listed():
    from turbo_rl.config import Config

    gen = _gen()
    text = gen.tables()

    def keys(model, prefix=""):
        for name, field in model.model_fields.items():
            key = f"{prefix}.{name}" if prefix else name
            ann = field.annotation
            if isinstance(ann, type) and hasattr(ann, "model_fields"):
                yield from keys(ann, key)
            else:
                yield key

    for key in keys(Config):
        assert f"| `{key}` |" in text, key
