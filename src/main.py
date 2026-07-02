import json
from typing import Any


def function_prompt(prompt: str, functions: list[dict[str, Any]]) -> str:
    """Build the prompt used to make the model choose a function."""
    result = "Choose the function that matches the request.\n\n"
    for func in functions:
        result += f"- {func['description']} -> {func['name']}\n"
    result += f"\nRequest: {prompt}\n"
    result += "Function name:"
    return result


def parameter_prompt(prompt: str, function: dict[str, Any]) -> str:
    """Build the prompt used to extract a function's argument values."""

    if any("regex" in key for key in function["parameters"].keys()):
        resultat = "Answer: "
    else:
        resultat = "Parameters: "

    param_list = []
    for key, value in function['parameters'].items():
        param_list.append((f"{key} ({value['type']})"))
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

    def __init__(self, model: Any, visualize: bool = False):
        """Store the LLM SDK instance used for encoding and logits."""

        self.model = model
        self.visualize = visualize

        with open(self.model.get_path_to_vocab_file(), encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)

        self._text_ids = [_id for txt, _id in self.vocab.items()
                          if txt.count("\\") != 1 and '\n' not in txt
                          and '\t' not in txt and '\r' not in txt
                          and '**' not in txt]

        self._num_ids = [id for txt, id in self.vocab.items()
                         if txt and all(c in "0123456789.-," for c in txt)
                         and '..' not in txt and '--' not in txt
                         and ',,' not in txt]

    def select(self, prompt: str, functions: list[dict[str, Any]]) -> str:
        """Select a function name using constrained decoding."""

        selection_prompt = function_prompt(prompt, functions)

        ids = self.model.encode(selection_prompt)[0].tolist()

        good_tokens = [self.model.encode(f["name"])[0].tolist()
                       for f in functions]
        names = [f["name"] for f in functions]
        chosen: list[int] = []
        output = ""
        for position in range(max(len(c) for c in good_tokens)):
            alive = [c for c in good_tokens
                     if len(c) > position and c[:position] == chosen]
            if not alive:
                break
            allowed = {c[position] for c in alive}
            logits = self.model.get_logits_from_input_ids(ids)
            new_logits = [float("-inf")] * len(logits)
            for i in allowed:
                new_logits[i] = logits[i]
            nxt = new_logits.index(max(new_logits))
            ids.append(nxt)
            chosen.append(nxt)
            output += self.model.decode([nxt])
            if output.strip() in names:
                return str(output.strip())
        return output.strip() if output.strip() in names else ""

    def generate_value(self, prompt: str, key: str,
                       function: dict[str, Any], out: str) -> str:
        fn_type = function["parameters"][key]["type"]
        context = parameter_prompt(prompt, function)
        ids = self.model.encode(context)[0].tolist()
        out_tokens = self.model.encode(out)[0].tolist()

        prompt_token = self.model.encode(prompt)[0].tolist()

        value_tokens: list[int] = []
        value = ""
        for t in range(len(prompt_token)):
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
            if self.visualize:
                print(repr(token_text))

            value_tokens.append(next_token)
            value += token_text

            if fn_type == "integer":
                if "." in token_text or "," in token_text:
                    break
            if fn_type == "number":
                if "," in token_text:
                    break
            else:
                if '"' in token_text:
                    break

        if fn_type == "number":
            check_value = value.strip().split(',')[0].strip()
            return str(float(check_value))
        if fn_type == "integer":
            check_value = value.strip().split('.')[0].split(',')[0].strip()
            return str(int(check_value))
        else:
            check_value = value.strip().split('"')[0].strip()
            return check_value

    def extract(self, prompt: str, function: dict[str, Any]) -> dict[str, Any]:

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
        result: dict[str, Any] = json.loads(out)
        return result
