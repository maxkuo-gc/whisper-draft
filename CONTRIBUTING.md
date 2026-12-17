# Contributing

```bash
git clone https://github.com/maxkuo-gc/whisper-draft && cd whisper-draft
uv sync
uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
```

Tests use a tiny Whisper model with random weights, so they need neither a GPU nor a download. Changes to the draft model, the stored states or the loss change the released recipe: say in the pull request how you checked the result.
