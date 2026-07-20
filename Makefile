.PHONY: install test lint type train eval bench up
install: ; uv sync --group dev
test: ; uv run pytest -q
lint: ; uv run ruff check creativecheck tests
type: ; uv run mypy creativecheck
train: ; uv run --group train python -m creativecheck.train
eval: ; uv run python -m creativecheck.evaluate
bench: ; uv run python -m creativecheck.bench
up: ; docker compose up --build
