import sys

import pytest

from tokenizers import Encoding, Padding, Tokenizer, models, pre_tokenizers


@pytest.fixture
def compiled():
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "世界": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tokenizer.compile()


def test_encode_output_without_numpy(compiled, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)

    encoding = compiled.encode(("hello", "世界"), padding=Padding(length=4, pad_id=0))
    assert isinstance(encoding, Encoding)
    assert encoding.ids == [1, 2, 0, 0]
    assert encoding.attention_mask == [1, 1, 0, 0]
    assert compiled.encode("hello", output="encoding").ids == [1]

    ids = compiled.encode(("hello", "世界"), padding=Padding(length=4, pad_id=0), output="list")
    assert isinstance(ids, list)
    assert ids == encoding.ids
    assert all(type(token_id) is int for token_id in ids)
    assert compiled.encode("", output="list") == []

    with pytest.raises(ModuleNotFoundError, match="numpy"):
        compiled.encode("hello", output="numpy")


@pytest.mark.parametrize("text", ["", "hello 世界", ("hello", "世界")])
def test_encode_output_numpy(compiled, text):
    np = pytest.importorskip("numpy")

    expected = compiled.encode(text).ids
    array = compiled.encode(text, output="numpy")
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.int64
    assert array.shape == (len(expected),)
    assert array.tolist() == expected


def test_encode_output_rejects_unknown_format(compiled):
    encode = getattr(compiled, "encode")
    with pytest.raises(ValueError, match="output must be 'encoding', 'list', or 'numpy'"):
        encode("hello", output="array")
    with pytest.raises(TypeError):
        encode("hello", output=None)
    with pytest.raises(TypeError, match="positional"):
        encode("hello", "list")
