"""Core constrained-decoding pipeline: builds the LLM prompt, selects
    the matching function name token-by-token, extracts its parameters,
    and assembles the final JSON output."""

from llm_sdk.llm_sdk import Small_LLM_Model
import json
from typing import Any, List
import re
small_llm = Small_LLM_Model()


def taking_argument(dict_of_func: dict[str, Any]) -> str:
    """Format a function definition as a one-line '-name(params): description'
        string."""
    list_of_argument = []
    for key, value in dict_of_func['parameters'].items():
        list_of_argument.append(f'{key}: ({value['type']})')
    param = ", ".join(list_of_argument)
    return (f'-{dict_of_func["name"]}({param}): {dict_of_func["description"]}')


def feeding_llm_info(prompt: str,
                     list_of_functions: list[dict[str, Any]]) -> str:
    """Build the instruction prompt listing all functions and asking the model
                to pick the one best matching the user prompt."""
    res = ""
    for function in list_of_functions:
        res += taking_argument(function) + '\n'
        if function['name'] == "fn_substitute_string_with_regex":
            res += "-fn_substitute_string_with_regex: Use this when replacing "
            res += "characters, words, vowels, or patterns in a string "
            res += "using regex. Parameters:source_string,regex,replacement."
    res += f"\nUser prompt: {prompt}"
    res += "\n\nIMPORTANT: Choose the function"
    res += " whose description BEST matches the user prompt."
    res += "\nRead each function description carefully before choosing."
    res += "\nRespond with only the function name that matches."
    return res


def encoding(text: str) -> list[int]:
    """Encode text into a flat list of token ids using
    the model tokenizer."""
    tensor = small_llm.encode(text)
    return tensor[0].tolist()


def decoding(list_token: list[int]) -> str:
    """Decode a list of token ids back into text."""
    return small_llm.decode(list_token)


def finding_the_right_function(prompt: str,
                               functions: list[dict[str, Any]]) -> list[int]:
    """Pick the correct function by decoding its name token-by-token, using
                model logits to disambiguate names that share a prefix."""
    try:
        answer = []
        str_to_tokn = encoding(feeding_llm_info(prompt, functions))

        encode_names_function = [encoding(f['name']) for f in functions]
        lst_func_tokn = encode_names_function[:]

        position = 0
        while lst_func_tokn and position < max(len(n) for n in lst_func_tokn):
            tokens = (n[position] for n in lst_func_tokn if position < len(n))
            without_duplicate_tokens = set(tokens)
            if len(without_duplicate_tokens) == 1:
                chosen = without_duplicate_tokens.pop()
                answer.append(chosen)
            else:
                logits = (
                    small_llm.get_logits_from_input_ids(str_to_tokn + answer))
                not_good_token = [-float("inf")] * len(logits)
                for i in without_duplicate_tokens:
                    not_good_token[i] = logits[i]
                chosen = not_good_token.index(max(not_good_token))
                answer.append(chosen)
                new_list = []
                for n in lst_func_tokn:
                    if position < len(n) and n[position] == chosen:
                        new_list.append(n)
                lst_func_tokn = new_list
            position += 1

            if len(lst_func_tokn) == 1 and position == len(lst_func_tokn[0]):
                break
        if not answer:
            return []
        return answer
    except Exception as e:
        print(f"Error:(find_func) -> {e}")
        return []


def finding_param_of_right_funct(prompt: str,
                                 right_fct: list[Any],
                                 fncts: list[Any]) -> dict[Any, float | str]:
    """Generate and extract the parameter values for the chosen function,
                coercing each to the type declared in its definition."""
    try:
        function_name = decoding(right_fct)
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
        info_func_tkn = encoding(res)
        generated = []
        params = {}
        parenthse = []

        for key, value_type in matched_function['parameters'].items():
            key_tokens = encoding(f'"{key}":')
            generated += key_tokens

            value_tokens: List[int] = []
            for _ in range(max(len(f['name']) for f in fncts)):
                logits = (small_llm.get_logits_from_input_ids
                          (info_func_tkn + generated + value_tokens))
                next_token = logits.index(max(logits))
                decoded_token = decoding([next_token])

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

            check_value = decoding(value_tokens).strip().strip('"')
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


def final_output(prompt: str, functions: List[dict[str, Any]]) -> str:
    """Force-generate the final JSON object (prompt, name, parameters)
        for the chosen function and return it up to the closing braces."""
    generated = []
    prompt_state = -1
    name_state = -2
    param_state = -3
    the_right_funct_tokn = finding_the_right_function(prompt, functions)
    t = finding_param_of_right_funct(prompt, the_right_funct_tokn, functions)
    the_function_parameters_tokens = t
    good_prompt = prompt.replace('\\', '\\\\').replace('"', '\\"')
    token_prompt = encoding(good_prompt)
    force_state: list[Any] = [
                encoding('{'), encoding('"'), encoding('prompt'),
                encoding('"'), encoding(':'), encoding('"'),
                prompt_state, encoding('"'), encoding(','), encoding('"'),
                encoding('name'), encoding('"'), encoding(':'), encoding('"'),
                name_state, encoding('"'), encoding(','), encoding('"'),
                encoding('parameters'), encoding('"'), encoding(':'),
                param_state, encoding('}')
            ]
    j = 0
    while j < len(force_state):

        if force_state[j] == prompt_state:
            for token in token_prompt:
                generated.append(token)
            j += 1
        elif force_state[j] == name_state:
            for token in the_right_funct_tokn:
                generated.append(token)
            j += 1
        elif force_state[j] == param_state:
            param_json = json.dumps(the_function_parameters_tokens)
            for token in encoding(param_json):
                generated.append(token)
            j += 1
        else:
            generated.extend(force_state[j])
            j += 1
    result = decoding(generated)
    end = result.find('}}') + 2
    return result[:end]

# # print(final_output("Format template: Say \"hello\" to {name}",
# extract_functions("./data/input/functions_definition.json")))
# functions = extract_functions("data/input/functions_definition.json")
# Check(name="fn_multiply_numbers", prompt="test",
# parameters={"a": 3.0, "b": "5"}, functions=functions)