import json
from pathlib import Path
from src.io.schema import assert_valid
def test_schemas_load():
    assert_valid({"schema_version":"1.0.0","tokens":[["a","."]]}, "corpus")
    assert_valid({"schema_version":"1.0.0","labels":[["word","."]]}, "punct.labels")
    assert_valid({"schema_version":"1.0.0","version":"0.1.0","dim":2,"size":3}, "embeddings")

