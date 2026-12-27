class _Message:
    """Dict-like message, as verifiers' pydantic CustomBaseModel messages."""

    def __init__(self, role, content, **extra):
        self.role, self.content = role, content
        for k, v in extra.items():
            setattr(self, k, v)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)


def normalize_messages(value, *, field_name: str = "messages"):
    if isinstance(value, str):
        return [_Message("text", value)]
    out = []
    for message in value:
        if isinstance(message, dict):
            out.append(_Message(**message))
        elif hasattr(message, "role") and hasattr(message, "content"):
            out.append(message)
        else:
            raise TypeError(f"Invalid {field_name} item type: {type(message).__name__}.")
    return out
