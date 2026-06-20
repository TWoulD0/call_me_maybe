import json
from typing import Any, List
import re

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
        result += "use if needed:\n"
        result += ' "[aeiou]" or "\\d+"\n\n'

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

    def encoding(self, text: str) -> list[int]:

        tensor = self.model.encode(text)
        return tensor[0].tolist()


    def decoding(self,list_token: list[int]) -> str:
        """Decode a list of token ids back into text."""
        return self.model.decode(list_token)


    def extract(self, prompt: str, right_fct: list[Any], fncts: list[Any]) -> dict[Any, float | str]:
        try:
            function_name = right_fct
            matched_function = None
            for function in fncts:
                if function['name'] == function_name:
                    matched_function = function
                    break
            if matched_function is None:
                return {}
            if matched_function['name'] == "fn_reverse_string":
                resultat = "Parameters: {"
            else:
                resultat = "Answer: {"

            param_list = []
            for key, value in matched_function['parameters'].items():
                param_list.append((f'{key} ({value['type']})'))
            res = (
                f'Extract JSON parameter values from this user request.\n'
                f'Function: {matched_function["description"]}\n'
                f'Parameters: {", ".join(param_list)}\n'
                f'Request: "{prompt}"\n'
                f'{resultat}'
            )
            info_func_tkn = self.encoding(res)
            generated = []
            params = {}
            parenthse = []

            for key, value_type in matched_function['parameters'].items():
                key_tokens = self.encoding(f'"{key}":')
                generated += key_tokens

                value_tokens: List[int] = []
                for _ in range(max(len(f['name']) for f in fncts)):
                    logits = (self.model.get_logits_from_input_ids
                            (info_func_tkn + generated + value_tokens))
                    next_token = logits.index(max(logits))
                    decoded_token = self.decoding([next_token])

                    if ('(' in decoded_token or '[' in decoded_token
                            or '{' in decoded_token):
                        parenthse.append(decoded_token)
                    elif ((')' in decoded_token or ']' in decoded_token
                            or '}' in decoded_token) and len(parenthse) != 0):
                        value_tokens.append(next_token)
                        parenthse.pop()
                        continue
                    if '}' in decoded_token and len(parenthse) == 0:
                        break
                    value_tokens.append(next_token)

                check_value = self.decoding(value_tokens).strip().strip('"')
                check_value = check_value.split('"')[0].rstrip(',').strip()
                if not check_value:
                    params[key] = 0.0 if value_type['type'] == 'number' else ""
                elif value_type['type'] in ('number', 'integer'):
                    match = re.search(r'-?\d+\.?\d*', check_value)
                    if match:
                        if value_type['type'] == 'integer':
                            params[key] = int(match.group())
                        else:
                            params[key] = float(match.group())
                    else:
                        params[key] = 0
                else:
                    params[key] = check_value

                generated += value_tokens

            return params
        except Exception as e:
            print(f"Error:(find_param)->{e}")
            return {}
