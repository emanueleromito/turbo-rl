class Parser:
    def parse_answer(self, completion):
        if isinstance(completion, str):
            return completion
        for m in reversed(completion):
            if m.get("role") == "assistant":
                return m.get("content")
        return None
