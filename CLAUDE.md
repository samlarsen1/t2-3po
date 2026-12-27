# t2-3po

## System context

Part of the T2 droid system. The hub repo is `../t2-hq`:
read its `ARCHITECTURE.md` and `PLAN.md` before changing how this repo interacts with the others.
Repos sit side by side in one development directory (`$T2_SRC`) and one apps directory (`$T2_APPS`).

- `../t2-d2`: buys dips; places buy orders on its own timers
- `../t2-k2`: harvests gains from overbought holdings; places sell orders
- `../t2-bb8`: harvests the Trading212 instrument list; metadata only
- `../t2-hq`: hub; plan, architecture, orchestrator and Telegram interface

t2-3po is the advisory layer. It reads the other droids' configuration and run reports and suggests changes, such as moving a stock in t2-d2 from `mild` to `moderate` or adding a holding. It never edits their files and never places orders.
This repo must keep working standalone: never import a sibling repo's code. Changes to the
shared droid contract (run reports, exit codes, locks) are agreed in `t2-hq` first.

## Rules

- **Read-only.** Never add a Trading212 call other than GET, and never edit another droid's files.
  Suggestions are written as reports and proposals for the operator to act on.
- **Advice is checked by code.** `advise` drafts with the model, but every suggestion is validated
  in `advise.py` (`check_draft`, `threshold_problem`) against the droids' configuration and t2-bb8's
  instrument list before it is shown. Figures the model sees come from code (`prices.py`,
  `runlog.py`), never from the model. Only allow-listed settings are adjustable (`configs.py`).
- **Configuration is found by `source.py`**: `T2_CONFIG_DIR`, then the droids' own files, then
  `examples/`. A setting that is wrong stops the run. `examples/` and `t2config.py` are copies from
  t2-hq: change them there and run `bin/t2-config sync t2-3po`. Never put real settings in this repo.
- **Free models only.** The council runs on Gemini's free tier or a local Ollama model
  (`MODEL_PROVIDER=google|ollama`). Don't add a paid provider. Keep Gemini requests paced and
  retried, falling back through the models in `GEMINI_MODEL` (`pacing.py`, `build_model` in
  `agents.py`) so a run stays inside the free tier's limits.
- **Follow the T2 droid contract** (t2-hq `CONTRACT.md`): every run writes a run report and exits 0/1/2/3, runs take the run lock and the shared `t212_lock()` while fetching the portfolio. `t2contract.py` is vendored from t2-hq: never edit it here; change it in t2-hq and run `bin/t2-contract sync`.
- **Never create, read or edit `.env`.** Document variables in `.env.example` with placeholders.
- Tests make no network or model calls: use mock transports or `FunctionModel`.
- **Only a new version is deployed.** A pull request that changes the code, its dependencies or anything
  else that gets deployed raises the version in `pyproject.toml` (and `uv.lock`). The `New version`
  check enforces it: never skip or loosen it. `version.yml` is a copy; the original is in `t2-hq`.
- Commit only on `feature/<name>`, `bug/<name>`, `task/<name>` or `hotfix/<name>` branches.
