from .parser import load_functions, load_prompts
from llm_sdk.llm_sdk import Small_LLM_Model
from .main import Model
import json
import os
import argparse
from .models import Output


def main() -> None:
    """Run the full function-calling pipeline."""

    parser = argparse.ArgumentParser()
    prompts_path = "./data/input/function_calling_tests.json"
    functions_path = "./data/input/functions_definition.json"
    result_path = "./data/output/function_calling_results.json"
    parser.add_argument("--functions_definition", default=functions_path)
    parser.add_argument("--input", default=prompts_path)
    parser.add_argument("--output", default=result_path)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    func = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)

    small_llm = Small_LLM_Model()
    model = Model(small_llm, visualize=args.visualize)

    results = []

    for p in prompts:
        prompt = p["prompt"]

        fn_name = model.select(prompt, func)
        if fn_name is None or fn_name == "":
            print(f"No function matched for prompt: {prompt}")
            continue
        function = next(f for f in func if f["name"] == fn_name)

        parameters = model.extract(prompt, function)

        output = Output(prompt=prompt, name=fn_name, parameters=parameters)
        results.append(output.model_dump())

    directory = os.path.dirname(args.output)
    os.makedirs(directory, exist_ok=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
