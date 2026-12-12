# Security Policy

## Supported versions

Only the latest commit on the default branch is supported.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

Use GitHub's private reporting on this repository (Security tab, "Report a
vulnerability"). If that option is not enabled, open a public issue that says only
that you need a private channel, without any details, and the maintainer
(@rezkymaulanaid) will reach out.

## What matters most here

- **Secrets:** the LLM API key (`LLM_API_KEY` or a provider-specific one), the YouTube OAuth client and token, and the GitHub
  token must never be logged, committed or printed. Report any code path that does.
- **The approval gate:** nothing may be rendered or uploaded without a valid
  approval comment from the repository owner or a collaborator with write access.
  Anything that bypasses `scripts/approve.py` is a vulnerability.
- **Workflow injection:** report any use of untrusted issue or comment text inside
  a workflow `run:` step or shell command.
