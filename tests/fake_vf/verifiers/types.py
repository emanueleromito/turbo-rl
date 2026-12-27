import json
from collections.abc import Mapping
from typing import Any


class State(dict):
    INPUT_FIELDS = ["prompt", "answer", "info", "example_id"]

    def __getitem__(self, key: str) -> Any:
        if key in self.INPUT_FIELDS and "input" in self:
            input_obj = super().__getitem__("input")
            if key in input_obj:
                return input_obj[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.INPUT_FIELDS and "input" in self:
            input_obj = super().__getitem__("input")
            if key in input_obj:
                input_obj[key] = value
                return
        super().__setitem__(key, value)


def normalize_task_payload(value: object) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("Serialized task payloads must decode to a mapping.")
    return dict(value)


def task_payload_from_info(info: object) -> dict[str, Any] | None:
    if isinstance(info, str):
        info = json.loads(info)
    if not isinstance(info, Mapping):
        return None
    task_payload = info.get("task")
    return None if task_payload is None else normalize_task_payload(task_payload)


def flatten_task_input(input_data: Mapping[str, Any]) -> dict[str, Any]:
    task_payload = task_payload_from_info(input_data.get("info"))
    if task_payload is not None:
        return task_payload
    direct_task_payload = input_data.get("task")
    if direct_task_payload is not None:
        return normalize_task_payload(direct_task_payload)
    return dict(input_data)
