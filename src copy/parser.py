import json
import sys
from typing import Any


def load_json(path: str) -> Any:
    """Read and parse a JSON file."""

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in '{path}': {e}")
        sys.exit(1)
    except OSError as e:
        print(f"❌ Error: could not read file: {e}")
        sys.exit(1)


def load_prompts(prompts_path: str) -> list[dict[str, str]]:
    """Load and validate the list of natural-language prompts."""

    prompts = load_json(prompts_path)

    if not isinstance(prompts, list):
        print("❌ Error: prompts file must contain a JSON array")
        sys.exit(1)

    result: list[dict[str, str]] = []
    for i, p in enumerate(prompts):
        if not isinstance(p, dict):
            print(f"❌ prompt {i + 1} is not a JSON object")

        elif "prompt" not in p:
            print(f"❌ missing or invalid 'prompt' key in prompt {i + 1}")

        elif not isinstance(p["prompt"], str) or not p["prompt"].strip():
            print(f"❌ missing or invalid 'prompt' value in prompt {i + 1}")

        else:
            result.append(p)

    if not result:
        print("❌ Error: no valid prompt found")
        sys.exit(1)

    return result


def load_functions(functions_path: str) -> list[dict[str, Any]]:
    """Load and validate the available function definitions."""

    functions = load_json(functions_path)

    if not isinstance(functions, list):
        print("❌ Error: functions file must contain a JSON array")
        sys.exit(1)

    result: list[dict[str, Any]] = []
    for i, f in enumerate(functions):
        if not isinstance(f, dict):
            print(f"❌ function {i + 1} is not a JSON object")

        elif ("name" not in f or "description" not in f
                or "parameters" not in f):
            print(f"❌ missing or invalid 'function' key in function {i + 1}")

        elif not isinstance(f["name"], str) or not f["name"].strip():
            print(f"❌ missing or invalid 'name' in function {i + 1}")

        elif (not isinstance(f["description"], str)
                or not f["description"].strip()):
            print(f"❌ missing or invalid 'description' in function {i + 1}")

        elif not isinstance(f["parameters"], dict):
            print(f"❌ missing or invalid 'parameters' in function {i + 1}")

        else:
            result.append(f)

    if not result:
        print("❌ Error: no valid function found")
        sys.exit(1)

    return result
