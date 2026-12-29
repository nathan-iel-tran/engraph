#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CL="$REPO/scripts/changelog.sh"
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

TMP="$(mktemp -d)"
export TRASH_DIR="$TMP/trash"
W="$TMP/w"
mkdir "$W" && cd "$W"
git init -q . && git config user.email t@example.invalid && git config user.name t
mkdir changelog.d
echo readme > changelog.d/README.md
printf '# Changelog\n\n## Unreleased\n\n### Fixed\n- **Old fix** — text\n\n### CI\n- **chore-2: ci thing** — text\n\n## v1.0.0 (2026-01-01)\n\n### Fixed\n- **Ancient** — text\n' > CHANGELOG.md
git add -A && git commit -qm init

echo "-- next"
echo "frag" > changelog.d/feat-5.md
check "next feat skips fragments" '[ "$("$CL" next feat)" = feat-6 ]'
check "next chore skips CHANGELOG IDs" '[ "$("$CL" next chore)" = chore-3 ]'
check "next rejects bad type" '! "$CL" next bogus 2>/dev/null'

echo "-- check"
check "check passes on good fragments" '"$CL" check >/dev/null'
echo "x" > changelog.d/oops.md
check "check flags bad name" '! out=$("$CL" check 2>&1) && echo "$out" | grep -q oops.md'
mv changelog.d/oops.md "$TMP/"
printf 'one\ntwo\n' > changelog.d/fix-9.md
check "check flags two-line fragment" '! out=$("$CL" check 2>&1) && echo "$out" | grep -q fix-9.md'
echo "dup" > changelog.d/chore-2.md
mv changelog.d/fix-9.md "$TMP/"
check "check flags ID already in CHANGELOG" '! out=$("$CL" check 2>&1) && echo "$out" | grep -q chore-2'
mv changelog.d/chore-2.md "$TMP/"

echo "-- compile"
echo "**New fix** — text" > changelog.d/fix-9.md
echo "plain text" > changelog.d/perf-3.md
"$CL" compile >/dev/null
check "compile files a titled fragment under its section with the ID" 'grep -qx -- "- \*\*fix-9: New fix\*\* — text" CHANGELOG.md'
check "compile puts the new fix above the old one in Fixed" '[ "$(grep -n "fix-9" CHANGELOG.md | cut -d: -f1)" -lt "$(grep -n "Old fix" CHANGELOG.md | cut -d: -f1)" ]'
check "compile creates Added and Changed sections in Unreleased" 'grep -qx -- "- \*\*feat-5\*\* — frag" CHANGELOG.md && grep -qx -- "- \*\*perf-3\*\* — plain text" CHANGELOG.md && grep -qx "### Added" CHANGELOG.md && grep -qx "### Changed" CHANGELOG.md'
check "compile leaves released sections alone" '[ "$(sed -n "/^## v1.0.0/,\$p" CHANGELOG.md | grep -c "^- ")" = 1 ]'
check "compile consumes the fragments" '[ -z "$(ls changelog.d | grep -v README.md)" ]'

W2="$TMP/w2"
mkdir -p "$W2/changelog.d"
cd "$W2"
echo "first" > changelog.d/chore-1.md
"$CL" compile --version v2.0.0 >/dev/null
check "compile builds CHANGELOG.md from nothing with a versioned heading" 'grep -qx "## Unreleased" CHANGELOG.md && grep -q "^## v2.0.0 (" CHANGELOG.md && grep -qx -- "- \*\*chore-1\*\* — first" CHANGELOG.md'
exit "$fail"
