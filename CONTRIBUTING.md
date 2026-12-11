# Contributing to Starprint

Thanks for helping. This project is small on purpose, so changes should be too.

## Setup (Linux, e.g. Linux Mint / Ubuntu)

```bash
sudo apt install ffmpeg fonts-inter python3-venv
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # only needed for real API calls
```

## Before you open a pull request

```bash
python -m compileall -q main.py scripts tests
python -m pytest -q                                     # no API keys, no network
python main.py --dry-run --offline --type short --variant 1 --short-index 1
```

The last command renders a real 1080x1920 Short from the offline fixture. If it
fails, a change broke the render pipeline even if the unit tests are green.

## Guidelines

- Keep each change focused: one problem, one pull request.
- Every bug fix needs a test that fails without the fix.
- Match the surrounding style; do not reformat code you are not changing.
- Do not commit `.env`, `client_secret.json`, `token.json` or anything in `output/`.
- Generated content must keep the disclaimer and the no-promises rules enforced in
  `scripts/research.py`.

## Licence

By contributing you agree that your contribution is released under the MIT
licence in `LICENSE`. The bundled Inter fonts keep their own SIL Open Font
License (`assets/fonts/LICENSE.txt`).
