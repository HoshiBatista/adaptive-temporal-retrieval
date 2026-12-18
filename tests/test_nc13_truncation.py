import importlib.util

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

SPEC = importlib.util.spec_from_file_location("truncation", "experiments/run_nc13_truncation.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def tokenizer():
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "document": 4, "probe": 5}
    vocab.update({f"q{i}": i + 6 for i in range(200)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        cls_token="<s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )


def test_head_tail_preserves_exact_token_ids_and_equal_document_budget():
    base = tokenizer()
    query = " ".join(f"q{i}" for i in range(180))
    doc = "document " * 500
    head = module.QueryPairTokenizer(base, query, "head")
    tail = module.QueryPairTokenizer(base, query, "head_tail")
    original = base(query, add_special_tokens=False)["input_ids"]
    assert head.query_ids == original[:128]
    assert tail.query_ids == original[:64] + original[-64:]
    first = head([query], [doc], max_length=384)
    second = tail([query], [doc], max_length=384)
    assert first["input_ids"].shape == second["input_ids"].shape == (1, 384)
    assert first["input_ids"][0, 131:].tolist() == second["input_ids"][0, 131:].tolist()
    assert first["attention_mask"].tolist() == second["attention_mask"].tolist()


def test_short_control_matches_original_pair_without_decode_reencode():
    base = tokenizer()
    query = "q1 q2"
    docs = ["document " * 500, "document"]
    actual = module.QueryPairTokenizer(base, query, "head_tail")(
        [query, query], docs, max_length=384
    )
    expected = base(
        [query, query],
        docs,
        max_length=384,
        truncation="longest_first",
        padding=True,
        return_tensors="pt",
    )
    assert actual["input_ids"].tolist() == expected["input_ids"].tolist()
    assert actual["attention_mask"].tolist() == expected["attention_mask"].tolist()
    with pytest.raises(ValueError):
        module.QueryPairTokenizer(base, query, "unknown")
