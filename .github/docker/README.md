<!--- SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0 -->

# GitHub Actions CI Images

Base images for [`.github/workflows/ci.yml`](../workflows/ci.yml), built from `Dockerfile` (`lint`, `docs`, `build`, and `test` targets) and pushed to `ghcr.io/nvidia/cutile-python/<name>:<YYYY-MM-DD>-<short_id>` by [`.github/workflows/build-images.yml`](../workflows/build-images.yml).

## Updating existing images

1. Edit `Dockerfile`, `scripts/fetch-xla.sh`, `.github/workflows/build-images.yml`, `docs/requirements.txt`, or `test/requirements.txt`.
2. Merge to `main` (or trigger `Build CI Images` with `workflow_dispatch` on `main`). Each matrix job authenticates with `GITHUB_TOKEN` (`packages: write`) and pushes its tag if that tag is not already in GHCR.
3. Copy the `images` output block from the `Summarize Image Tags` step summary into [`.github/workflows/ci.yml`](../workflows/ci.yml).

## Adding a new image package

1. Add the new entries (such as `build_py_<ver>_x86_64` and `test_py_<ver>_x86_64`) to `jobs.build.strategy.matrix.include` and the `KEYS` list in [`.github/workflows/build-images.yml`](../workflows/build-images.yml), plus `jobs.images.outputs` in [`.github/workflows/ci.yml`](../workflows/ci.yml).
2. Let `Build CI Images` publish the new package names first rather than pushing them from the CLI with a personal token. First-time publication from the workflow with `GITHUB_TOKEN` and `LABEL org.opencontainers.image.source="https://github.com/NVIDIA/cutile-python"` links each package to `NVIDIA/cutile-python`, inherits the repository's visibility, and grants the repository `Admin` (including `Write`) access automatically.
