import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer


def test_long_query_pair_fits_budget_without_network_or_text_decoding():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "x": 3}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    args = (["x " * 100], ["x"])
    options = {"truncation": "only_second", "max_length": 16}
    with pytest.raises(Exception, match="Truncation error"):
        tokenizer(*args, **options)
    safe = LongestFirstPairTokenizer(tokenizer)
    result = safe(*args, **options)
    assert len(result["input_ids"][0]) == 16
    assert result["input_ids"][0].count(1) == 1 and result["input_ids"][0].count(2) == 2
    assert safe.unk_token == "[UNK]"
    assert safe(["x"], ["x"], **options) == tokenizer(["x"], ["x"], **options)
