import json
from typing import Any


def function_prompt(prompt: str, functions: list[dict[str, Any]]) -> str:
    """Build the prompt used to make the model choose a function."""

    result = "Available functions:\n\n"
    for func in functions:
        result += f"Function: {func['name']}\n"
        result += f"Description: {func['description']}\n\n"

    result += f"User request: {prompt}\n"
    result += "Answer with ONLY the function name.\n\n"
    result += "Function:"

    return result


def parameter_prompt(prompt: str, function: dict[str, Any]) -> str:
    """Build the prompt used to extract a function's argument values."""

    if any("regex" in key for key in function["parameters"].keys()):
        resultat = "Answer: "
    else:
        resultat = "Parameters: "

    param_list = []
    for key, value in function['parameters'].items():
        param_list.append((f'{key} ({value['type']})'))
    result = (
        f'Extract JSON parameter values from this user request.\n'
        f'Function: {function["description"]}\n'
        f'Parameters: {", ".join(param_list)}\n'
        f'Request: "{prompt}"\n'
        f'{resultat}'
    )

    return result


class Model:
    """Function-calling engine driven by constrained decoding."""

    def __init__(self, model: Any):
        """Store the LLM SDK instance used for encoding and logits."""

        self.model = model

        with open(self.model.get_path_to_vocab_file(), encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)

        self._text_ids = [id for txt, id in self.vocab.items()
                          if '\\' not in txt and '\n' not in txt
                          and '\t' not in txt and '\r' not in txt
                          and '**' not in txt]

        self._num_ids = [id for txt, id in self.vocab.items()
                         if txt and all(c in "0123456789.-" for c in txt)]

    def select(self, prompt: str, functions: list[dict[str, Any]]) -> str:
        """Select a function name using constrained decoding."""

        selection_prompt = function_prompt(prompt, functions)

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

            logits = self.model.get_logits_from_input_ids(ids)
            new_logits = [float("-inf")] * len(logits)
            for i in available_tokens:
                new_logits[i] = logits[i]
            next_token = new_logits.index(max(new_logits))
            ids.append(next_token)

            token_text = self.model.decode([next_token])
            output += token_text
            position += 1

            # try:
            cleaned_output = str(output.strip())
            for name in function_names:
                if cleaned_output == name:
                    return cleaned_output

        return ""

    def generate_value(self, prompt: str, key: str, function: dict, out: str
                       ) -> str:
        fn_type = function["parameters"][key]["type"]
        context = parameter_prompt(prompt, function)
        ids = self.model.encode(context)[0].tolist()
        out_tokens = self.model.encode(out)[0].tolist()

        prompt_token = self.model.encode(prompt)[0].tolist()

        value_tokens: list[int] = []
        value = ""
        for _ in range(len(prompt_token)):  # len of description
            logits = self.model.get_logits_from_input_ids(
                ids + out_tokens + value_tokens)

            if fn_type == "number" or fn_type == "integer":
                available_tokens = self._num_ids
            else:
                available_tokens = self._text_ids

            new_logits = [float("-inf")] * len(logits)
            for i in available_tokens:
                new_logits[i] = logits[i]

            next_token = new_logits.index(max(new_logits))
            token_text = self.model.decode([next_token])
            print(repr(token_text))

            value_tokens.append(next_token)
            value += token_text

            if fn_type == "number" or fn_type == "integer":
                if token_text == ".":
                    break
            else:
                if '"' in token_text:
                    break

        check_value = value.strip().split('"')[0].split('.')[0].strip()

        if fn_type == "number":
            return str(float(check_value))
        else:
            return check_value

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
