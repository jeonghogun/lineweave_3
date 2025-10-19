from src.io.utils import tokenize, detokenize
def test_roundtrip_basic():
    s = "나는 행복했다, 그리고 웃었다."
    toks = tokenize(s)
    rec = detokenize(toks)
    assert "".join(toks) == "".join(tokenize(rec))

