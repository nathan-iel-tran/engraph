# Changelog fragments
Each PR adds one file, `changelog.d/<id>.md`, where `<id>` is the change ID (`feat-1`, `fix-2`, `docs-4`, `chore-3`, `perf-2`).
The file holds one markdown line in the CHANGELOG style, without the ID: `**Short title** — what changed and why`. Get a free ID with `scripts/changelog.sh next <type>`; it also counts sibling worktrees and branch names, so a branch named `<id>-<slug>` reserves the ID.
`scripts/changelog.sh check` validates fragments (CI). `scripts/changelog.sh compile [--version vX.Y.Z]` folds them into `CHANGELOG.md` at release as `- **<id>: Short title** — ...` under `### Added` (feat), `### Fixed` (fix) or `### Changed` (docs, chore, perf).
