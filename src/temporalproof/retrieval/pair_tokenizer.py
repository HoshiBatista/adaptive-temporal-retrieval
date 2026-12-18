"""Explicit alternative pair truncation for inputs with arbitrarily long queries."""


class LongestFirstPairTokenizer:
    """Keep the original tokenizer and special tokens, bound the whole pair length.

    Unlike only_second, this can truncate a long query too. It is an explicitly
    different inference recipe; historical experiment adapters remain unchanged.
    """

    def __init__(self, wrapped):
        self.wrapped = wrapped

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def __call__(self, *args, **kwargs):
        if kwargs.get("truncation") != "only_second":
            raise ValueError("pair adapter expects the original only_second CE call")
        return self.wrapped(*args, **(kwargs | {"truncation": "longest_first"}))
