# Starprint

![Workflow Status](https://img.shields.io/github/actions/workflow/status/rezkymaulanaid/Starprint/draft.yml?label=draft)
![Workflow Status](https://img.shields.io/github/actions/workflow/status/rezkymaulanaid/Starprint/publish.yml?label=publish)
![Last Commit](https://img.shields.io/github/last-commit/rezkymaulanaid/Starprint?color=blue)
![Issues](https://img.shields.io/github/issues/rezkymaulanaid/Starprint)
![License](https://img.shields.io/github/license/rezkymaulanaid/Starprint)
![Stars](https://img.shields.io/github/stars/rezkymaulanaid/Starprint?style=social)
![Forks](https://img.shields.io/github/forks/rezkymaulanaid/Starprint?style=social)
![Watchers](https://img.shields.io/github/watchers/rezkymaulanaid/Starprint?style=social)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?logo=githubactions&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-video-007808?logo=ffmpeg&logoColor=white)
![edge-tts](https://img.shields.io/badge/TTS-edge--tts-purple)
![YouTube API](https://img.shields.io/badge/YouTube%20Data%20API-v3-FF0000?logo=youtube&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-OpenAI--compatible-black)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)
![Made with ❤️](https://img.shields.io/badge/made%20with-%E2%9D%A4%EF%B8%8F-red)
![Repo Size](https://img.shields.io/github/repo-size/rezkymaulanaid/Starprint)

Semi-automated YouTube pipeline for **Starprint**, a personality-psychology channel about MBTI and cognitive functions, life-path numerology as a tradition, and zodiac as folklore and history.

The pipeline drafts three genuinely different scripts, opens **one GitHub Issue** for approval, and only then produces and uploads the video. There is exactly one human decision per episode: reply `1`, `2`, or `3`.

Everything can run on free tiers: any OpenAI-compatible LLM API for scripts (Groq by default; OpenRouter, OpenAI, local servers and other gateways work too), edge-tts for narration, ffmpeg + Pillow for video, GitHub Actions for scheduling, and the YouTube Data API for upload.

> **No approval, no video.** If nobody approves by publish time, the workflow posts a reminder and uploads nothing.

---

## Contents

1. [How it works](#1-how-it-works)
2. [Repository layout](#2-repository-layout)
3. [Prerequisites](#3-prerequisites)
4. [Free accounts you need](#4-free-accounts-you-need)
5. [Google Cloud and YouTube OAuth](#5-google-cloud-and-youtube-oauth)
6. [Local setup and first render](#6-local-setup-and-first-render)
7. [Push to GitHub and configure Actions](#7-push-to-github-and-configure-actions)
8. [The approval workflow](#8-the-approval-workflow)
9. [Changing the schedule and cadence](#9-changing-the-schedule-and-cadence)
10. [Quota and cost](#10-quota-and-cost)
11. [Troubleshooting](#11-troubleshooting)
12. [Compliance and content rules](#12-compliance-and-content-rules)
13. [Tests](#13-tests)
14. [License](#14-license)

---

## 1. How it works

```text
01:00 UTC  draft.yml
  plan.yaml + history.json
        │
        ▼
  LLM: 3 variants (different angle, hook, structure, sources)
        │
        ▼
  GitHub Issue  [pending-approval]
  "Reply 1, 2, or 3"

10:00 UTC  publish.yml
  find newest pending issue
        │
        ├── no valid approval ──► comment reminder, upload nothing, exit 2
        │
        ▼
  selected variant
        │
        ├── edge-tts narration + word timings
        ├── visuals: stock video → photo/Ken Burns → typographic card
        ├── ffmpeg: 1920×1080 long-form or 1080×1920 Short
        ├── long-form: .srt uploaded via captions.insert (not burned)
        ├── Short: word-level .ass burned in
        ├── thumbnail 1280×720
        ▼
  YouTube resumable upload (private by default)
        │
        ▼
  comment with the video URL, label published, close issue, append history.json
```

Long-form runs once a week (Monday by default). Shorts are cut from the long-form narration on Tuesday, Thursday, and Saturday. Each Short is one idea from one chapter, with its own hook and burned captions.

The three variants are validated before the issue is opened: 5–7 chapters, at least two real sources, the exact disclaimer, no promises, no duplicate of a published title or thesis, and 1,164–1,954 words of narration per variant (the target is 1,200–1,700; the limits are `target_words` −3% / +15%). Invalid output is retried with the problems fed back to the model, then rejected rather than published.

---

## 2. Repository layout

```text
.
├── .github/workflows/
│   ├── draft.yml          # 01:00 UTC, creates the approval issue
│   ├── publish.yml        # 10:00 UTC, produces + uploads approved work
│   └── ci.yml             # tests, YAML validation, compile check
├── assets/
│   ├── fonts/             # Inter (SIL Open Font License)
│   └── palette.json       # colours + font paths
├── content/
│   ├── plan.yaml          # queued topics
│   ├── history.json       # published episodes (anti-duplication)
│   ├── sample_episode.json# offline fixture
│   └── episodes/          # drafted episodes (created at runtime)
├── scripts/
│   ├── llm.py             # provider-agnostic OpenAI-compatible chat client
│   ├── research.py        # prompts, 3-variant flow, schema validation, compliance scan
│   ├── approve.py         # GitHub Issue gate
│   ├── tts.py             # edge-tts + word timings
│   ├── captions.py        # SRT and karaoke ASS
│   ├── visuals.py         # provider fallback chain, cards, clips
│   ├── build_video.py     # timeline, crossfades, mux
│   ├── thumbnail.py       # 1280×720 thumbnail
│   ├── upload.py          # OAuth + YouTube resumable upload
│   └── utils.py           # config, logging, retry, ffmpeg helpers
├── tests/
├── config.yaml
├── main.py
├── requirements.txt
├── .env.example
├── LICENSE            # MIT
├── CONTRIBUTING.md
├── SECURITY.md
└── README.md
```

Runtime output goes to `output/<episode-id>/` and is gitignored: narration, visuals, captions, MP4s, thumbnails, manifest, credits.

---

## 3. Prerequisites

- Python **3.10+** (CI and this repo are tested on 3.12)
- **ffmpeg** and **ffprobe** on `PATH`
- A font with broad Latin coverage; Inter is bundled
- Git and, for GitHub operations, the `gh` CLI or a browser

Check:

```bash
python3 --version
ffmpeg -version | head -1
ffprobe -version | head -1
```

Ubuntu/Debian/Linux Mint:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg fonts-inter python3-venv
```

ffmpeg **4.3 or newer** is required (the `xfade` filter). Mint 21 ships 4.4 and Mint 22 ships 6.1; the pipeline was verified end to end on 6.1.

macOS:

```bash
brew install ffmpeg
```

Windows: install ffmpeg and add its `bin` folder to `PATH`.

---

## 4. Free accounts you need

| Service | Why | Free tier | Required? |
| --- | --- | --- | --- |
| An LLM API ([Groq](https://console.groq.com) by default, or any other; see 4.1) | Script + research JSON | Groq documents `openai/gpt-oss-120b` at 30 requests/min, 8K tokens/min, 200K tokens/day (check yours at console.groq.com/settings/limits). Other providers: whatever they charge | Yes for new scripts |
| [Pixabay](https://pixabay.com/api/docs/) | Stock video and photos | Free API key, 100 requests/60s | Yes for real footage |
| [Unsplash](https://unsplash.com/developers) | Extra photos | Demo app: 50 requests/hour | Optional |
| GitHub | Repo, Issues, Actions | Free for public repos | Yes |
| Google Cloud | YouTube upload | Free quota, 10,000 units/day | Yes for upload |

Openverse and Wikimedia Commons need no key and are used automatically after the keyed providers.

Without `PIXABAY_API_KEY`, photos can still come from Openverse/Wikimedia, but there is **no stock video** — the result is mostly Ken Burns and cards. Without any reachable provider, the pipeline stops with a clear error instead of rendering a slideshow.

---

### 4.1 Choosing an LLM provider

Script writing goes through one small client (`scripts/llm.py`) that speaks the OpenAI chat-completions format: `POST {base_url}/chat/completions` with `Authorization: Bearer <key>`. Any service that offers that works, free or paid. Choose it in `config.yaml` under `research:` (or with the `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL` environment variables). The key goes in `LLM_API_KEY`, or in the provider's own variable.

| `provider` | Base URL (built in) | Key variable | `model` |
| --- | --- | --- | --- |
| `groq` (default) | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | defaults to `openai/gpt-oss-120b`; waits 62 s between the 3 requests (Groq's 8K tokens/min limit) |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | you must set it, exactly as listed at openrouter.ai/models |
| `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | you must set it |
| `custom` | you must set `base_url` | `LLM_API_KEY` | you must set it |

Examples (`config.yaml`):

```yaml
research:                      # OpenRouter
  provider: openrouter
  model: <model id from openrouter.ai/models>
```

```yaml
research:                      # any other OpenAI-compatible gateway
  provider: custom
  base_url: https://<host>/v1  # copy it from the provider's docs; no /chat/completions
  model: <model id exactly as the provider lists it>
```

A local server such as LM Studio also works (`base_url: http://localhost:1234/v1`); plain `http://` is accepted only for `localhost`.

Good to know:

- **Vikey.ai, Sakelar.ai and similar services** were not verified by the maintainer: no public documentation could be found for them. If one documents an OpenAI-compatible endpoint, use `provider: custom` with the base URL and model id from its docs, then run the draft once to confirm (see Troubleshooting for the error messages).
- The model must be able to return long, valid JSON (a whole script per request, about 5,000 output tokens at most). Very small models fail the validator and are retried, then rejected.
- Providers disagree on a few parameters. If one answers 400 and names `response_format`, `temperature`, or the token-limit field, the request is adapted and retried automatically. For anything else, `research.extra_body` and `research.extra_headers` add fields to every request.
- Paid providers are not slowed down: the pause between requests defaults to 0 (set `research.pause_seconds` to change it).
- The key is never printed, and error messages hide it.

## 5. Google Cloud and YouTube OAuth

This is the part people usually get wrong. Follow it in order.

### 5.1 Create the project and enable the API

1. Open <https://console.cloud.google.com/> and create a project, e.g. `starprint-upload`.
2. Go to **APIs & Services → Library**, search **YouTube Data API v3**, click **Enable**.

### 5.2 Configure the OAuth consent screen

1. **APIs & Services → OAuth consent screen** (now **Google Auth Platform**).
2. **Branding**: app name `Starprint`, support email, developer contact. Save.
3. **Data access**: add both scopes:
   - `https://www.googleapis.com/auth/youtube.upload`
   - `https://www.googleapis.com/auth/youtube.force-ssl`
4. **Audience**:
   - User type: **External**
   - Add your own Google account as a **test user** while the app is in Testing.
5. **Publish app** when you are ready for uploads to keep working.

> **Testing mode expires refresh tokens after 7 days.** Uploads will start failing with `invalid_grant`. Either publish the app (verification may be required for public use) or re-run `--authenticate` weekly. For a personal channel that uploads only its own videos, publishing the app and completing verification is the durable option.

### 5.3 Create the desktop client

1. **APIs & Services → Credentials → Create credentials → OAuth client ID**.
2. Application type: **Desktop app**. Name: `starprint-cli`.
3. **Download JSON**.
4. Rename it to `client_secret.json` and put it in the repo root.

Never commit this file. It is already in `.gitignore`.

### 5.4 Authorise once locally

```bash
python main.py --authenticate
```

A browser opens. Sign in with the Google account that owns the Starprint channel (or has upload permission), approve both scopes. The flow writes `token.json` in the repo root, next to `client_secret.json`.

If you are on a headless machine, run this on your laptop and copy `token.json` to the machine or into the GitHub secret described below.

### 5.5 Encode both files for GitHub Actions

```bash
base64 -w0 client_secret.json   # Linux
base64 -i client_secret.json    # macOS
base64 -w0 token.json
```

Copy each output into the matching repository secret (section 7).

---

## 6. Local setup and first render

```bash
git clone https://github.com/<you>/starprint.git
cd starprint

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

Edit `.env`:

```dotenv
LLM_API_KEY=...               # or GROQ_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY
PIXABAY_API_KEY=...
UNSPLASH_ACCESS_KEY=...          # optional
GITHUB_TOKEN=...                 # only needed for --draft writing an issue
GITHUB_REPOSITORY=you/starprint
```

### Offline smoke test (no keys, no network)

```bash
python main.py --dry-run --offline --type long --variant 1
```

This uses `content/sample_episode.json`, silent narration timed to the script, synthetic gradient footage, and a real MP4. Use it to check ffmpeg, fonts, and the timeline. **Offline output is not publishable**: there is no voice and the footage is generated.

### Low-spec machines (for example 6 GB RAM, an old dual-core CPU)

Rendering is the only heavy step. In a 1-core, 4 GB cloud sandbox, joining the 66 clips of an 8-minute 1080p long-form peaked at about **1.6 GB of RAM** and did not finish within 4.5 minutes. It has not been measured on an old laptop, so expect it to be slow. Recommended split:

- On the laptop, run the Short smoke test (about one minute in that sandbox):
  `python main.py --dry-run --offline --type short --variant 1 --short-index 1`
- To check long-form logic locally, temporarily set `video.long_form.width: 640`, `height: 360` and `video.x264_preset: ultrafast` in `config.yaml`. The whole 8-minute offline long-form then built in well under a minute there. Revert before committing.
- Leave real 1080p renders to the GitHub Actions runners.

### Real local render

```bash
python main.py --dry-run --type long --variant 1
```

This calls the LLM (or reuses a drafted episode), edge-tts, and the visual providers, but does not upload. Output:

```text
output/<episode-id>/
├── episode.json
├── variant.json
├── narration.mp3 / .wav
├── timings.json
├── captions.srt
├── visuals_long/       # clips, cards, manifest.json, credits.json
├── thumbnail.jpg
└── <episode-id>-variant-1.mp4
```

A Short:

```bash
python main.py --dry-run --type short --variant 1 --short-index 1
```

Output: `short_01.mp4`, 1080×1920, burned karaoke captions, ≤60 seconds.

Produce a specific drafted episode:

```bash
python main.py --dry-run --type long --episode 2026-12-14-why-mbti-feels-accurate
# or a path
python main.py --dry-run --type long --episode content/episodes/2026-12-14-why-mbti-feels-accurate.json
```

---

## 7. Push to GitHub and configure Actions

The pipeline uses GitHub Issues as the approval UI, so the repository must be **public** for a free account to run scheduled Actions reliably (private repos have limited free minutes). The content itself is not secret.

```bash
git add .
git commit -m "Initial Starprint pipeline"
git branch -M main
git remote add origin https://github.com/<you>/starprint.git
git push -u origin main
```

In **Settings → Secrets and variables → Actions**, add:

| Secret | Value |
| --- | --- |
| `LLM_API_KEY` | API key of your LLM provider (or use `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) |
| `PIXABAY_API_KEY` | Pixabay API key |
| `UNSPLASH_ACCESS_KEY` | Unsplash access key (optional) |
| `YOUTUBE_CLIENT_SECRET_JSON` | `base64 -w0 client_secret.json` |
| `YOUTUBE_TOKEN_JSON` | `base64 -w0 token.json` |

To switch provider without editing the repository, add optional **variables** (not secrets) `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`; they override `config.yaml`.

Then:

1. **Settings → Actions → General → Workflow permissions** → **Read and write permissions**. The workflows declare `issues: write` and `contents: write`, but the repository setting must allow them.
2. **Actions** tab → enable workflows if prompted.
3. Run **Draft episode** once with **Run workflow** to test. It should open an issue labelled `pending-approval`.
4. Reply `1` and run **Publish approved episode** manually. Check the video is private, then change `default_privacy` in `config.yaml` when you are ready.

`GITHUB_TOKEN` is provided automatically inside Actions. Locally, `--draft` needs a token with `issues: write` on the repo; use a fine-grained PAT in `.env`.

---

## 8. The approval workflow

### Draft

```bash
python main.py --draft            # real LLM call
python main.py --draft --offline  # sample episode, for testing the issue
```

For each long-form day it:

1. picks the first `queued` topic in `content/plan.yaml` that is not in `history.json` and has no file in `content/episodes/`;
2. asks the model for the three variants **one request at a time** (each request stays small, and Groq documents only about 8K tokens per minute for its default model, less than three full scripts), pausing between requests when the provider needs it (62 s on Groq, none elsewhere), so drafting takes a few minutes on Groq. Each variant gets a different role (accessible, contrarian, historical) and sees the earlier ones so the **angles, hooks, and chapter structures** differ;
3. validates the schema, sources, disclaimer, word count, and duplicates;
4. saves `content/episodes/<id>.json`;
5. opens one issue titled `[Draft] <episode-id> — <title of variant 1>` with label `pending-approval`; only then is the episode file saved, so a failed draft never leaves a stuck topic.

A draft nobody answered is closed at the next draft run with the label `expired`, and its topic returns to the queue. A draft that **was** approved but not yet published is left alone, and no new draft is created until it is published.

The issue contains, for each variant: angle, title, hook, full chapter narration, sources, description, tags, and thumbnail concept. Read it, then reply with a single comment:

```text
2
```

`variant 2`, `Variant 3`, and ` 1 ` are accepted. Anything else, bot comments, and comments from users without write access are ignored. The **newest** valid comment wins, so you can change your mind before publish time.

### Publish

```bash
python main.py --publish --dry-run       # local only, no upload
python main.py --publish                 # needs approval, uploads
python main.py --publish --type short
```

At 10:00 UTC:

- **Long-form day:** find the pending issue, parse the approval, produce that variant, upload, upload the `.srt` as a caption track, set the thumbnail, comment the URL, add `published`, remove `pending-approval`, close the issue, append `history.json`.
- **Short day:** take the most recent published long-form from `history.json`, produce the next unused `short_clip`, upload as a Short with burned captions.
- **No approval:** log `PUBLISH SKIPPED`, post a reminder comment, upload nothing, exit code `2`. The workflow turns that into a warning and a green run, so you do not get daily failure emails.
- **Wrong day:** exit `0` without doing anything, unless `--dry-run`/`--offline` or an explicit `--type` was passed.

Manual production without GitHub:

```bash
python main.py --publish --dry-run --offline --type long --variant 3 --episode content/sample_episode.json
```

`--no-upload` produces locally even when credentials exist.

### What the human gate does *not* do

It does not review visual quality, music rights, or factual accuracy beyond the automated source count. Read the draft. The sources are listed in the issue for a reason.

---

## 9. Changing the schedule and cadence

Edit `config.yaml`:

```yaml
schedule:
  draft_time_utc: "01:00"
  publish_time_utc: "10:00"
  long_form_days: [monday]
  shorts_days: [tuesday, thursday, saturday]
```

- Times are UTC. `10:00 UTC = 17:00 WIB = 18:00 WITA`.
- The cron entries stay daily; the script decides whether today is a production day. This means changing cadence never requires touching YAML workflows.
- To pause, disable the workflow in the Actions tab or empty the day lists.
- To change length or aspect, edit `video.long_form` / `video.short`. Keep `min_seconds` consistent with your script length; validation refuses a long-form under 8 minutes.
- To change the narrator, set `audio.narrator_voice` to any edge-tts voice, e.g. `en-GB-SoniaNeural`. Keep one voice per channel for consistency.
- `audio.rate` controls pacing. It ships at `-10%` so a 1,200–1,700 word script lands in the 8–12 minute window. If you write shorter scripts, slow the rate further rather than padding the text; the build rejects a long-form under `video.long_form.min_seconds`.

Add topics to `content/plan.yaml`:

```yaml
- id: attachment-styles
  series: Relationships
  number: 6
  type: long_form
  topic: "Attachment styles"
  thesis_angle: "Attachment labels describe patterns, not verdicts."
  status: queued
```

The draft will not reuse a topic already present in `history.json`.

---

## 10. Quota and cost

YouTube Data API quota resets daily at midnight Pacific. The default project gets **10,000 units/day**.

| Operation | Units |
| --- | --- |
| `videos.insert` (resumable upload) | ~1,600 |
| `captions.insert` | ~400 |
| `thumbnails.set` | ~50 |
| **One long-form publish** | **~2,050** |

A long-form plus several Shorts fits comfortably in one day. The blocker is not quota but the OAuth app status: an unaudited app can only upload **private** videos, and Testing-mode tokens expire every 7 days.

Costs at this scale: LLM free tier (Groq) or your provider's per-token price, Pixabay free, edge-tts free, GitHub Actions free for public repos, YouTube upload free. A paid LLM key is optional.

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No module named edge_tts` | venv not active / deps missing | `source .venv/bin/activate && pip install -r requirements.txt` |
| `Invalid response from the TTS service` | edge-tts endpoint changed or blocked | Upgrade: `pip install -U edge-tts`; retry. The code already retries 3× with backoff. |
| No word timings / captions drift | `WordBoundary` not returned | The client requests `WordBoundary` explicitly. Check the edge-tts version and network; timings are cached in `timings.json`. |
| `invalid_grant` on upload | Testing-mode refresh token expired (7 days) | Publish the OAuth app, or re-run `--authenticate` and update `YOUTUBE_TOKEN_JSON`. |
| `403 quotaExceeded` | Daily 10,000 units used | Wait for midnight Pacific; do not loop uploads. |
| `403` from YouTube on upload | Unaudited app / wrong channel / scope missing | Uploads stay private until audit; confirm the token was created with both scopes and the correct Google account. |
| `No stock visuals` | All providers failed or keys missing | Set `PIXABAY_API_KEY`; check the log for 403/429; Openverse is rate-limited to 200/day. |
| Pixabay `400` | Missing/invalid key | Create a key at pixabay.com/api/docs. Empty keys are skipped by design. |
| ffmpeg `No such filter: 'xfade'` | ffmpeg older than 4.3 | Install ffmpeg 4.3+ (`ffmpeg -version`). |
| `No model configured` | The provider has no default model | Set `research.model` in `config.yaml` or `LLM_MODEL`, using the id exactly as the provider lists it. |
| `Authentication failed (HTTP 401/403)` | Wrong or missing key, or a key for a different provider | Check the key and that `provider` / `base_url` match it. |
| `Payment required (HTTP 402)` | No credits on a paid provider | Top up, or switch provider. |
| `Not found (HTTP 404)` | Wrong base URL path or model id (a retired model gives this too; `llama-3.3-70b-versatile` was shut down on 2026-08-16) | Use the base URL from the provider's docs (no `/chat/completions`) and a current model id. |
| `did not return JSON ... web page` | `base_url` points at a website or dashboard | Copy the API base URL from the provider's documentation. |
| `rate limit or token budget hit (429/413)` | Per-minute or per-day limit | Drafting already waits and retries. A *daily* limit stops the run on purpose; re-run after the reset. Raise `research.pause_seconds` if per-minute limits keep tripping. |
| `Could not reach ...` | Network or DNS problem, or the local server is not running | Check the base URL and your connection; for a local server, start it first. |
| Long-form under 8 minutes | Script too short for the voice | Increase `target_words`; the validator rejects videos below `min_seconds`. |
| Workflow has no permission to comment | Repo Actions permissions read-only | Settings → Actions → General → Read and write. |
| Draft issue not created | Not a long-form day, or no queued topic | Use `--draft --offline` to test; add a topic to `plan.yaml`. |
| Publish run green but nothing uploaded | No approval / off-day / no published long-form for a Short | Read the log; the reminder comment explains which. |
| `git push` fails in Actions | Concurrent state change | The workflow rebases before pushing; re-run the job if the race persists. |
| Captions look off on a Short | Word timings approximate | Adjust `max_words`/`max_chars` in `captions.build_ass`; re-render. |

Logs are structured and human-readable. Use `--verbose` locally for debug output.

---

## 12. Compliance and content rules

Starprint is educational personality content, not fortune-telling.

- **Framing:** MBTI and cognitive functions as a popular framework with limits; life path and numerology explicitly as **tradition**; zodiac as **folklore and history**. No personal predictions, no promises about money, love, health, or success.
- **Sources:** every script needs at least two real references, included in the description. The validator rejects fewer. This does not replace reading them.
- **Disclaimer:** every description contains exactly: *For entertainment and educational purposes only. Not psychological, medical, or financial advice.*
- **No AI therapist:** narration uses a general "we/you" voice and does not give sensitive advice or diagnose.
- **Anti-duplication:** `history.json` blocks repeated titles and theses; the prompt also receives published titles.
- **No auto-publish:** the issue gate is mandatory.
- **Music:** none by default. A local file can be configured, but you are responsible for its licence.
- **Visual credits:** provider, author, licence, and source URL are written to `credits.json`. Keep them for your records; add attribution to the description when the licence requires it (Unsplash and Openverse in particular).
- **YouTube decides monetisation.** This pipeline follows the spirit of the rules, but no automation can guarantee review outcomes. Avoid sensational claims, medical framing, and reused content.

Do not commit `.env`, `client_secret.json`, or `token.json`. The `.gitignore` covers all three.

---

## 13. Tests

```bash
python -m pytest -q
```

The suite runs without API keys or network access. It covers config validation, schema and compliance checks, duplicate rejection, SRT/ASS generation, approval parsing (including unauthorised and bot comments), the one-request-per-variant LLM flow, provider settings and adaptation (including an end-to-end run against a local OpenAI-compatible server), rate-limit handling, GitHub retry/pagination/expiry, provider fallback behaviour, and timeline math. A few tests also run **real ffmpeg** on tiny clips (they are skipped when ffmpeg is missing), because mocked renders once hid a broken timeline.

CI runs the same tests plus workflow YAML validation, `compileall`, and an offline render of a real Short on every push.

### Definition of done

```bash
# 1. Long-form, offline, deterministic: valid 1920×1080 MP4 ≥ 8 min + thumbnail + .srt
#    (heavy at 1080p: see "Low-spec machines" in section 6)
python main.py --dry-run --offline --type long --variant 1

# 2. Short: 1080×1920, ≤ 60 s, burned captions
python main.py --dry-run --offline --type short --variant 1 --short-index 1

# 3. Unit tests
python -m pytest -q

# 4. Workflow sanity
python -c "import yaml,pathlib; [yaml.safe_load(p.read_text()) for p in pathlib.Path('.github/workflows').glob('*.yml')]"
```

Expected: MP4s in `output/<episode-id>/`, `thumbnail.jpg`, `captions.srt`, `credits.json`, and a green test run. Offline renders use synthetic footage and silence by design; use a real run before publishing.

---

## 14. License

Starprint is released under the [MIT License](LICENSE), Copyright (c) 2026 rezkymaulanaid. The bundled Inter fonts keep their own SIL Open Font License (`assets/fonts/LICENSE.txt`). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

---

Built for a channel that would rather skip a day than upload something it cannot defend.
