from .parser import load_functions, load_prompts
from llm_sdk.llm_sdk import Small_LLM_Model
from .main import Model
import json
import os
import sys


def main():
    func = load_functions()
    prompts = load_prompts()
    sys.exit(0)
    small_llm = Small_LLM_Model()
    model = Model(small_llm)

    results = []

    for p in prompts:
        prompt = p["prompt"]

        fn_name = model.select(prompt, func)
        if fn_name is None:
            print(f"No function matched for prompt: {prompt}")
        function = next(f for f in func if f["name"] == fn_name)

        parameters = model.extract(prompt, function)

        results.append({
            "prompt": prompt,
            "name": fn_name,
            "parameters": parameters
        })

    os.makedirs("./data/output", exist_ok=True)

    with open("./data/output/function_calling_results.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
