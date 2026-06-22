*This project has been created as part of the 42 curriculum by watoumi.*

# call me maybe

## Description

**call me maybe** is a function-calling tool that translates natural-language
prompts into structured function calls. Given a request like
`"What is the sum of 2 and 3?"`, the program does **not** answer `5` — instead
it produces a machine-readable call:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

The core idea is **constrained decoding**: rather than prompting a small
language model (`Qwen/Qwen3-0.6B`, ~0.6B parameters) and hoping it returns
valid JSON, the program intervenes at the logit level on every generation step,
masking out tokens that would break the expected structure. This turns an
unreliable ~30%-valid free generation into output that is structurally
guaranteed to match the target schema.

The program reads two input files (a list of prompts and a set of function
definitions), runs each prompt through a two-stage pipeline (function selection,
then parameter extraction), and writes the results to a single JSON file.

## Instructions

The project uses a Python virtual environment (`venv`) with `pip` for
dependency management.

### Environment setup (42 machines)

The `/home` partition on 42 machines is too small to hold the model weights and
package caches, so all caches are redirected to `/goinfre` before installing or
running anything:

```sh
export XDG_CACHE_HOME=$HOME/goinfre/.cache
export PIP_CACHE_DIR=$HOME/goinfre/.cache/pip
export HF_HOME=$HOME/goinfre/.cache/huggingface
export TRANSFORMERS_CACHE=$HOME/goinfre/.cache/huggingface
export TORCH_HOME=$HOME/goinfre/.cache/torch

mkdir -p $HOME/goinfre/.cache/pip
mkdir -p $HOME/goinfre/.cache/huggingface
mkdir -p $HOME/goinfre/.cache/torch
```

### Installation

```sh
python3 -m venv venv
source venv/bin/activate
pip install numpy pydantic
```

`numpy` and `pydantic` are the only packages used directly by the code in
`src/`. The provided `llm_sdk` (copied into the project root) additionally
requires `torch`, `transformers`, and `huggingface_hub` at runtime to download
and run the Qwen model — these are **dependencies of the SDK, not imported
anywhere in `src/`**:

```sh
pip install torch transformers huggingface_hub
```

### Running

```sh
python3 -m src
```

A `Makefile` is provided with the standard targets: `make install`, `make run`,
`make debug`, `make clean`, `make lint`, and `make lint-strict`.

### Input format

- `function_calling_tests.json` — a JSON array of objects, each with a `prompt`
  string.
- `functions_definition.json` — a JSON array of function definitions, each with
  a `name`, a `description`, a `parameters` map (name → `{"type": ...}`), and a
  `returns` type.

### Output format

A JSON array where each object contains exactly `prompt`, `name`, and
`parameters`. The output is always valid, parseable JSON.

## Algorithm explanation

The pipeline runs in two stages, both built on the SDK's
`get_logits_from_input_ids`.

### Stage 1 — Function selection (`Model.select`)

The model is shown the available function names and descriptions and asked to
emit a function name. Instead of trusting the raw output, selection is
constrained to the set of valid function names:

1. Each candidate function name is tokenized into its sequence of token IDs.
2. Generation proceeds one token at a time. At position *n*, the set of
   *allowed* tokens is the set of tokens that appear at position *n* in **any**
   candidate name whose prefix is still consistent with what has been generated
   so far.
3. The model's logits are computed, then every token outside the allowed set is
   set to `-inf`. The argmax of the masked logits is chosen.
4. Generation stops as soon as the accumulated output exactly matches a complete
   function name.

This guarantees the selected name is always a real function from the
definitions — the model never invents a name, and it cannot drift off into prose.

### Stage 2 — Parameter extraction (`Model.extract`)

Parameter extraction uses a **scaffold-and-fill** strategy. The JSON structure
is never generated freely by the model; the program writes the structural tokens
deterministically and only lets the model produce the *values*:

1. For each parameter, the program itself emits the key tokens (`"key":`) so the
   object structure is fixed.
2. The model then generates the value, with bracket-depth tracking so nested
   delimiters are balanced and generation stops cleanly at the closing brace of
   the object.
3. The raw generated value is post-processed and **coerced to the declared
   type**: `number` → `float`, `integer` → `int` (via a regex that extracts the
   numeric portion), everything else → trimmed `string`. Empty extractions fall
   back to a type-appropriate default (`0.0` / `""`).

Because the keys and overall object shape are produced by code rather than the
model, the result is always a parseable object whose keys match the schema
exactly.

## Design decisions

- **Validation at the input boundary with pydantic.** Input files are validated
  with pydantic models the moment they are loaded, not deep inside the pipeline.
  Malformed rows (e.g. a missing `prompt` key) are caught at the edge, turning a
  would-be `KeyError` crash into a controlled, reported event. Downstream code
  can then trust its data.
- **Constrain selection, scaffold extraction.** Function *names* form a small,
  fixed, closed set, so strict prefix masking is the natural fit. *Values* are
  open-ended, so a deterministic scaffold around the model's value generation
  gives structural guarantees without needing a full per-character grammar.
- **Type coercion as the schema-enforcement layer.** Rather than masking digit /
  dot / minus tokens character-by-character, the declared type from
  `functions_definition.json` is enforced during post-processing. This keeps the
  value-generation loop simple while still guaranteeing the output type matches
  the schema.
- **No reliance on private SDK internals.** Only the public SDK surface
  (`encode`, `decode`, `get_logits_from_input_ids`) is used, as required.

## Performance analysis

- **Accuracy.** On the provided test set, function selection is reliable because
  the masking makes any non-function output impossible; the only failure mode is
  selecting the *wrong* valid function on a genuinely ambiguous prompt.
  Parameter extraction is accurate on the common cases (numbers, simple strings,
  greetings, reversal) and degrades on the hardest case — the regex-substitution
  prompts, where three string arguments must be disentangled from one sentence.
- **JSON validity.** 100% of outputs are valid, parseable JSON, by construction:
  the structure is scaffolded in code and the function name is drawn from a
  closed set.
- **Speed.** All provided prompts process well under the 5-minute budget on
  standard hardware; the dominant cost is the per-token forward passes, not the
  surrounding logic.

## Challenges faced

- **Tensor vs. list mismatch.** The SDK's `encode` returns a tensor; the logit
  masking and ID concatenation work on plain lists. Forgetting `.tolist()`
  produced subtle type errors that were resolved by normalizing to lists at the
  encode boundary.
- **Knowing when to stop.** Naively generating a fixed number of value tokens
  either truncated long strings or ran past the end of the object. Bracket-depth
  tracking was added so generation stops at the object's closing brace rather
  than at an arbitrary token count.
- **Numeric coercion edge cases.** Converting a model-produced `"3.7"` directly
  with `int(...)` raised `ValueError`; the fix routes integer extraction through
  a float first. A regex extracts the numeric span so surrounding text does not
  poison the conversion.
- **Malformed input crashing the run.** A renamed/missing key in the test file
  caused a `KeyError` at startup. This was moved behind pydantic validation at
  load time so the program reports the bad entry instead of crashing.

## Testing strategy

- Ran the full provided test set end-to-end and verified each output object
  against the function definitions (correct name, all required keys present,
  types matching the declared schema).
- Verified output is parseable by reloading the result file with `json.load`.
- Exercised the error paths deliberately: a missing input file, a file
  containing invalid JSON, and an entry with a missing/renamed `prompt` key —
  confirming each produces a clear message rather than a traceback.
- Spot-checked edge cases called out by the subject: large numbers, empty
  strings, and multi-parameter functions.

## Example usage

```sh
$ python3 -m src
$ cat data/output/function_calling_results.json
[
  {
    "prompt": "What is the sum of 265 and 345?",
    "name": "fn_add_numbers",
    "parameters": {"a": 265.0, "b": 345.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

## Resources

- Constrained decoding / grammar-constrained generation — background reading on
  guiding token selection with logit masking.
- Byte-Pair Encoding (BPE) tokenization — to understand how text maps to the
  token IDs the SDK exposes.
- [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B) — the default model
  used by the SDK.
- [pydantic documentation](https://docs.pydantic.dev/) — input validation.

### Use of AI

AI was used as a reviewing and debugging aid: auditing the constrained-decoding
logic, diagnosing the tensor-vs-list and numeric-coercion bugs, and discussing
where input validation belongs in the architecture. All generated suggestions
were reviewed, tested, and integrated only where fully understood, in line with
the project's AI usage guidelines. The algorithm design and final implementation
decisions are the author's own.