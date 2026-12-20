# Terminal Helper

`ai_terminal.py` prints a Hugging Face chat reply. `fastai.py` streams an
OpenRouter reply as Markdown. Each command sends your question to its router
and the provider serving the model. Avoid sending secrets.

## Install

Use Python 3.11 or later. Run these commands in Bash or Zsh.

```sh
git clone https://github.com/VariableThe/Terminal_helper.git
cd Terminal_helper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install requests rich
```

On Windows, clone and enter the same directory, then run these in PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install requests rich
```

## Choose a model and run

Set only the credentials for the command you use. Provide them through your
environment or secret manager. The examples use placeholders. In PowerShell,
use `$env:NAME = 'value'` in place of `export NAME='value'`.

### Hugging Face

Set a [token with Inference Providers access](https://huggingface.co/settings/tokens)
and choose a chat ID from the [router catalog](https://router.huggingface.co/v1/models).
Check its pricing first. The command requires an explicit model because
requests can use credits or incur charges.

```sh
export HUGGINGFACE_API_TOKEN='<token>'
export HUGGINGFACE_MODEL='Qwen/Qwen3-30B-A3B-Instruct-2507'
python ai_terminal.py "Explain a Git rebase"
```

### OpenRouter

Set an [OpenRouter key](https://openrouter.ai/keys). The default is
`nvidia/nemotron-3.5-lightning:free`. Free models can be rate-limited or retired.

```sh
export OPENROUTER_API_KEY='<key>'
python fastai.py "Explain a Git rebase"
```

Set `OPENROUTER_MODEL` to another [listed chat model](https://openrouter.ai/models)
to override the default. Check its price and provider data policy. An explicit
paid ID can incur charges. For example, `export OPENROUTER_MODEL='openrouter/free'`
opts into [random selection among free models](https://openrouter.ai/openrouter/free).
The model, provider and data handling can vary between requests. Use
`unset OPENROUTER_MODEL` to restore the default.

Neither command retries with a different model or router. Failures print to
stderr and exit with status 1. Errors never echo raw transport exceptions or
provider bodies, which can contain credentials. A failed stream can leave partial text on stdout.
If the model is unavailable, check the catalog and change the relevant model
variable before trying again.

## Optional shortcuts

To use `ai` and `fa` from any directory in the current Bash or Zsh session,
define these functions from the repository root.

```sh
terminal_helper_dir="$PWD"
ai() { "$terminal_helper_dir/.venv/bin/python" "$terminal_helper_dir/ai_terminal.py" "$@"; }
fa() { "$terminal_helper_dir/.venv/bin/python" "$terminal_helper_dir/fastai.py" "$@"; }
```

## Offline tests

Run `python -m unittest -v` from the repository root with the environment active.
The tests mock the HTTP requests and supply dummy credentials.

## License

MIT
