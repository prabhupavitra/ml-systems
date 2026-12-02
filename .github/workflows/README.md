# Continuous Integration (`ml-systems`)

## Default Checks on Every Pull Request
- **Lint (`lint.yml`)**: Runs `ruff check`, `ruff format --check`, and `mypy` across `packages/` and `projects/`.
- **CPU Tests (`test.yml`)**: Automatically discovers every project under `projects/` and runs `pytest -m "not gpu"` in parallel.
- **Docs (`doc.yml`)**: Checks Markdown links whenever documentation files change.

## On-Demand Checks
- **GPU Tests (`test-gpu.yml`)**: Add the label `ci-full-test` to a PR, comment `/ok to test`, or trigger manually from the **Actions** tab.
- **Publish Release (`publish.yml`)**: Push a project-scoped tag (e.g., `git tag fraud-detection-v0.1.0 && git push --tags`) to build and publish its wheel to GitHub Releases.
