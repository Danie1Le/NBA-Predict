#!/usr/bin/env bash
# The scheduled job's publish step (.github/workflows/daily-picks.yml). Run it
# from the repository root in a full clone (the commit-time rule reads git
# blame, which a shallow clone can't answer).
#
# 1. Runs one daily run against the live ESPN feed into live/.
# 2. Runs the append-only guard on the Picks file against HEAD. Pushes made with
#    the workflow's GITHUB_TOKEN don't trigger CI, so this is the bot's check.
# 3. Commits live/ as github-actions[bot] and pushes to the branch it is on.
set -euo pipefail

# Push back to the branch that is checked out (actions/checkout checks out the
# branch a scheduled or dispatched run is for). Not GITHUB_REF_NAME, which can
# name another ref, and never a detached HEAD.
BRANCH="$(git symbolic-ref --quiet --short HEAD)" || {
  echo 'HEAD is detached; check out the branch to publish to.' >&2
  exit 1
}

# Picks are published to master only, so a run dispatched on another branch
# can't commit Picks anywhere. PUBLISH_PICKS_ANY_BRANCH_FOR_TESTS is for this
# script's own tests (backend/test_publish_picks.py) and is never set in CI.
if [ "$BRANCH" != 'master' ] && [ -z "${PUBLISH_PICKS_ANY_BRANCH_FOR_TESTS:-}" ]; then
  echo "On branch ${BRANCH}; Picks are only published from master." >&2
  exit 1
fi

export GIT_AUTHOR_NAME='github-actions[bot]'
export GIT_AUTHOR_EMAIL='41898282+github-actions[bot]@users.noreply.github.com'
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

report="$(cd backend && python dailyRun.py)"
echo "$report"
today="$(sed -n 's/^today: //p' <<<"$report")"

python backend/picksGuard.py check --base HEAD

git add -- live
if git diff --cached --quiet; then
  echo 'Nothing new in live/; no commit.'
  exit 0
fi
git commit -q -m "Daily run ${today}: Picks, results and Live Record" -m "$report"
git log -1 --format='Committed %H as %an <%ae> at %cI'

# If the push is rejected because the branch moved, merge it in and try again.
# Never rebase: that would recreate the Pick commit with a new committer time,
# and the commit-time rule scores Picks by that time.
attempts=3
for attempt in $(seq 1 "$attempts"); do
  if git push origin "HEAD:refs/heads/${BRANCH}"; then
    exit 0
  fi
  if [ "$attempt" -eq "$attempts" ]; then
    break
  fi
  echo "Push rejected (attempt ${attempt} of ${attempts}); merging origin/${BRANCH}."
  sleep "${PUBLISH_RETRY_DELAY:-5}"
  git pull --no-rebase --no-edit origin "refs/heads/${BRANCH}"
  # The merged Picks file must still only append to what is on the branch now.
  python backend/picksGuard.py check --base FETCH_HEAD
done
echo "Push failed after ${attempts} attempts." >&2
exit 1
