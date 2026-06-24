import json
import sys
from typing import Any
from pydantic import ValidationError
from .models import FunctionDef, Prompt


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
        try:
            prompt_model = Prompt.model_validate(p)
        except ValidationError as e:
            print(f"⚠️ Skipping invalid prompt {i + 1}: {e}")
            continue

        result.append(prompt_model.model_dump())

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
        try:
            function_model = FunctionDef.model_validate(f)
        except ValidationError as e:
            print(f"⚠️ Skipping invalid function {i + 1}: {e}")
            continue

        result.append(function_model.model_dump())

    if not result:
        print("❌ Error: no valid function found")
        sys.exit(1)

    return result
