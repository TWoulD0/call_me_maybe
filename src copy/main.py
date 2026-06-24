import re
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

    if function['name'] == "fn_reverse_string":
        resultat = "Parameters: {"
    else:
        resultat = "Answer: {"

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

    def extract(self, prompt: str, function: dict[str, Any]) -> dict[str, Any]:
        """Extract argument values for the selected function."""

        parameter = parameter_prompt(prompt, function)
        ids = self.model.encode(parameter)[0].tolist()

        generated = []
        params = {}
        parenthese = []

        for key, value in function['parameters'].items():
            key_tokens = self.model.encode(f'"{key}":')[0].tolist()
            generated += key_tokens
            value_tokens: list[int] = []

            for _ in range(50):
                logits = self.model.get_logits_from_input_ids(
                    ids + generated + value_tokens)
                next_token = logits.index(max(logits))
                token_text = self.model.decode([next_token])

                if '(' in token_text or '{' in token_text or '[' in token_text:
                    parenthese.append(token_text)
                elif ((')' in token_text or '}' in token_text or ']'
                       in token_text) and len(parenthese) != 0):
                    value_tokens.append(next_token)
                    parenthese.pop()
                    continue
                if '}' in token_text and len(parenthese) == 0:
                    break
                value_tokens.append(next_token)

            check_value = self.model.decode(value_tokens).strip().strip('"')
            check_value = check_value.split('"')[0].rstrip(',').strip()
            if not check_value:
                params[key] = 0.0 if value['type'] == 'number' else ""
            elif value['type'] in ('number', 'integer'):
                match = re.search(r'-?\d+\.?\d*', check_value)
                if match:
                    if value['type'] == 'integer':
                        params[key] = int(match.group())
                    else:
                        params[key] = float(match.group())
                else:
                    params[key] = 0
            else:
                params[key] = check_value

            generated += value_tokens
        return params
