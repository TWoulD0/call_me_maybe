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

    result += "Parameters:"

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

    def generate_value(self, prompt: str, key: str, function: dict, out: str
                       ) -> str:
        context = build_parameter(prompt, function) + out
        value = ""

        for _ in range(10):
            ids = self.model.encode(context + value)[0].tolist()
            scores = self.model.get_logits_from_input_ids(ids)
            next_token = scores.index(max(scores))
            token_text = self.model.decode([next_token])
            print(repr(token_text))
            if (token_text.strip() == ","
                    or token_text.strip() == "}"
                    or token_text.strip() == '"}'
                    or token_text.strip() == '",'):
                break
            value += token_text

        if function["parameters"][key]["type"] == "number":
            return str(float(value))
        else:
            return value

    def extract(self, prompt: str, function: dict) -> dict:

        keys = list(function["parameters"].keys())
        out = "{"
        for i, key in enumerate(keys):
            out += json.dumps(key) + ": "
            if function["parameters"][key]["type"] == "string":
                out += '"'
                out += self.generate_value(prompt, key, function, out) + '"'
            else:
                out += self.generate_value(prompt, key, function, out)
            if i < len(keys) - 1:
                out += ", "
        out += "}"

        return json.loads(out)
