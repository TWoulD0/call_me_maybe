import json
import sys


def load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in '{path}': {e}")
        sys.exit()
    except OSError as e:
        print(f"❌ Error: could not read file: {e}")
        sys.exit()


def load_prompts() -> list[dict[str, str]]:
    return load_json("./data/input/function_calling_tests.json")


def load_functions() -> list[dict[str, str]]:
    return load_json("./data/input/functions_definition.json")
