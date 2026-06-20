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

    if function['name'] == "fn_substitute_string_with_regex":
        result += "-fn_substitute_string_with_regex: Use this when replacing "
        result += "characters, words, vowels, or patterns in a string "
        result += "using regex. Parameters:source_string,regex,replacement.\n"
        result += "use /d+ \n\n"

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
        good_tokens = [
            self.model.encode(f["name"])[0].tolist() for f in functions]
        output = ""

        function_names = [fn["name"] for fn in functions]

        position = 0
        while position < max(len(lst) for lst in good_tokens):
            tokens = (
                lst[position] for lst in good_tokens if position < len(lst))
            available_tokens = set(tokens)

            scores = self.model.get_logits_from_input_ids(ids)
            new_scores = [-float("inf")] * len(scores)
            for i in available_tokens:
                new_scores[i] = scores[i]
            next_token = new_scores.index(max(new_scores))
            ids.append(next_token)

            token_text = self.model.decode([next_token])
            output += token_text
            position += 1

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

        ids = self.model.encode(context)[0].tolist()

        good_tokens = self.model.encode(prompt)[0].tolist()
        good_tokens += self.model.encode("}")[0].tolist()
        good_tokens += self.model.encode(",")[0].tolist()
        if function['name'] == "fn_substitute_string_with_regex":
            good_tokens += self.model.encode("/d+")[0].tolist()
            good_tokens += self.model.encode("[aeiouAEIOU]")[0].tolist()

        value = ""
        last_text = ""
        for _ in range(10):
            scores = self.model.get_logits_from_input_ids(ids)

            new_scores = [-float("inf")] * len(scores)
            for i in good_tokens:
                new_scores[i] = scores[i]

            next_token = new_scores.index(max(new_scores))
            ids.append(next_token)
            token_text = self.model.decode([next_token])
            if last_text != "":
                print(repr(token_text))
                if (token_text.strip() == ","
                        or token_text.strip() == "}"
                        or token_text.strip() == last_text.strip()):
                    break

            last_text = token_text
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

        try:
            return json.loads(out)
        except json.decoder.JSONDecodeError:
            pass
