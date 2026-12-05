# Agent Instructions for aida-x-train

Project overview, layer architecture, and contribution guidelines live in README.md and ei/README.md — read those first.

## Commit Style

One topic per commit: never bundle multiple features, or unrelated bug fixes, into a single commit.

Keep the commit message to a one-line subject (`<scope>: summary of the change`); skip the body unless a reviewer could not infer the change from the diff alone.

Trailer order matters, so the sign-off is always the last line:

```text
<scope>: summary of the change

Assisted-by: AGENT_NAME:MODEL_VERSION
Signed-off-by: Author Name <author@example.com>
```

Take `Signed-off-by` from the local git configuration (`git config user.name` / `user.email`); never fabricate a name or email.

## Core Rules for aida-x-train

1. **Config schema**: Use schema version 1 (`"version": 1`). If `version` is not present, it is treated as a v1 file.
2. **Model license vs code license**: The training code is MIT. Exported models (`.aidax`) default to the Non-Commercial license `CC BY-NC 4.0` in metadata unless overridden by the user.
3. **Causality & windowing**: Audio alignment must maintain strict causality (`CAUSAL_MARGIN >= 2`). Training segments cut inside region pieces must never cross join boundaries.
4. **Deployability check**: Models exported to `.aidax` must pass RTNeural deployability checks.
