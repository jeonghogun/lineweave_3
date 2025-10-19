import json
from jsonschema import validate, Draft202012Validator
from pathlib import Path

SCHEMA_DIR = Path("schemas")

def load_schema(name:str):
    with open(SCHEMA_DIR/f"{name}.schema.json","r",encoding="utf-8") as f:
        return json.load(f)

def assert_valid(obj, schema_name:str):
    schema = load_schema(schema_name)
    Draft202012Validator.check_schema(schema)
    validate(instance=obj, schema=schema)

