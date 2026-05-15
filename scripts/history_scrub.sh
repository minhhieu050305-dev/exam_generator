#!/usr/bin/env bash
# Rewrite the entire git history to remove any forbidden file that was
# committed earlier. Run this ONCE, on a mirror clone, before the first
# public push. Requires `git-filter-repo` (pip install git-filter-repo).
#
# This script is destructive. It MUST be reviewed before running.
# Read every line below and understand what it does.
#
# DO NOT run this against a worktree you care about — filter-repo refuses,
# and the recommended pattern is to mirror-clone and rewrite the mirror.
#
#   bash scripts/history_scrub.sh /path/to/scrub.git
#
# After it completes:
#   1. Inspect the rewritten history:   git log --oneline --stat
#   2. Force-push:                       git push --force --all
#                                        git push --force --tags
#   3. Coordinate with collaborators: everyone must re-clone — old hashes
#      are gone.

set -euo pipefail

REPO="${1:-}"
if [[ -z "$REPO" ]]; then
    echo "usage: bash scripts/history_scrub.sh /path/to/mirror.git" >&2
    exit 2
fi
if [[ ! -d "$REPO" ]]; then
    echo "error: $REPO does not exist or is not a directory" >&2
    exit 2
fi

if ! command -v git-filter-repo >/dev/null 2>&1; then
    echo "error: git-filter-repo not on PATH. Install with: pip install git-filter-repo" >&2
    exit 2
fi

cd "$REPO"

echo "Scrubbing $REPO ..."
git filter-repo \
    --invert-paths \
    --path-glob '*.docx' \
    --path-glob '*.pptx' \
    --path-glob '*.ppt' \
    --path-glob '*.pdf' \
    --path-glob 'data/question_bank.json' \
    --path-glob 'data/question_bank.raw.json' \
    --path-glob 'data/rubrics.json' \
    --path-glob 'data/topics.json' \
    --path-glob 'data/one_liners.json' \
    --path-glob 'user_data/**' \
    --path-glob '.env' \
    --path-glob '.env.*'

echo
echo "History rewritten. Verify with:"
echo "  git log --oneline --stat"
echo
echo "If it looks right, push the rewritten history:"
echo "  git push --force --all"
echo "  git push --force --tags"
echo
echo "Collaborators must re-clone — old commit hashes no longer exist."
