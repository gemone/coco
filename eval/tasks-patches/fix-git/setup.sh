#!/bin/bash
# Local fixture replacing the upstream clone: TheMikeMerrill/personal-site is
# gone (HTTP 404), so the original setup.sh fails at build time. The fixture
# keeps the task's recovery shape -- master holds the baseline while the
# "Move to Stanford" changes live only in a reflog-reachable dangling commit.
set -euo pipefail
git config --global user.email "test@example.com"
git config --global user.name "Test User"
mkdir -p /app/personal-site
cd /app/personal-site
git init -b master .
mkdir -p _includes _layouts
printf '# Personal site\n' > index.html
printf 'Baseline about text.\n' > _includes/about.md
printf '<!doctype html>\n<html><body>{{ content }}</body></html>\n' > _layouts/default.html
git add -A
git commit -m "Initial site"
printf 'Baseline about text, revised.\n' > _includes/about.md
git add -A
git commit -m "Tweak about page"
# The changes the user lost: commit them off-branch, then return to master.
git checkout HEAD~1
cp /app/resources/patch_files/about.md ./_includes/about.md
cp /app/resources/patch_files/default.html ./_layouts/default.html
git add -A
git commit -m "Move to Stanford"
git checkout master
