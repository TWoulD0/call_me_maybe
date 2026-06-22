import json


def build_function_selection_prompt(prompt: str, functions: list[dict]) -> str:
    result = "Available functions:\n\n"
    for func in functions:
        result += f"Function: {func['name']}\n"
        result += f"Description: {func['description']}\n\n"

    result += f"User request: {prompt}\n"
    result += "Answer with ONLY the function name.\n\n"
    result += "Function:"

    return result


def build_parameter(prompt: str, function: dict) -> str:
    result = f"function name: {function['name']}\n"
    result += f"function description: {function['description']}\n"
    result += f"function parameters: {function['parameters']}\n\n"

    result += f"User request: {prompt}\n"

    result += "Return ONLY valid JSON.\n"
    result += "Return same function parameters, "
    result += "but change the value to user request\n"
    result += "Example:\n"
    result += '{"a": 1, "b": 2}\n\n'

    result += "Answer:"

    return result


class FunctionSelector:
    def __init__(self, model):
        self.model = model

    def select(self, prompt: str, functions: list[dict]) -> str:
        selection_prompt = build_function_selection_prompt(prompt, functions)

        ids = self.model.encode(selection_prompt)[0].tolist()

        output = ""

        function_names = [fn["name"] for fn in functions]

        for _ in range(50):
            scores = self.model.get_logits_from_input_ids(ids)
            next_token = scores.index(max(scores))
            ids.append(next_token)

            token_text = self.model.decode([next_token])
            output += token_text

            # try:
            cleaned_output = output.strip()
            for name in function_names:
                if cleaned_output == name:
                    return cleaned_output


class ParameterExtractor:
    def __init__(self, model):
        self.model = model

    def extract(self, prompt: str, function: dict) -> dict:
        parameter = build_parameter(prompt, function)

        ids = self.model.encode(parameter)[0].tolist()

        output = ""

        for _ in range(50):
            scores = self.model.get_logits_from_input_ids(ids)
            next_token = scores.index(max(scores))
            ids.append(next_token)

            token_text = self.model.decode([next_token])
            output += token_text
            try:
                parameters = json.loads(output.strip())

                for key, info in function["parameters"].items():
                    if info["type"] == "number":
                        parameters[key] = float(parameters[key])

                return parameters

            except json.JSONDecodeError:
                pass
