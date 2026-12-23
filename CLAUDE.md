# Project Rules for Claude Code

## Git Policy

Claude must never run write git commands: `git add`, `git commit`, `git push`, `git merge`, `git rebase`. Never open a pull request. Only read-only git commands are allowed (`git status`, `git diff`, `git log`, `git branch`, etc.).

When work is finished, provide:
1. The list of files changed
2. A suggested commit message
3. The exact git commands for the user to run manually
