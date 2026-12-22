# Contributing

Bug reports and pull requests are welcome.

## Set up

The tests use a stand-in for the model, so they need neither torch nor the model download.

```sh
python -m pip install numpy soundfile soxr pyyaml pytest ruff
python -m pytest -q
ruff check .
```

## What must stay out of this repository

No audio, model files, ceiling files or reports, and no ceiling values or other measurements of a real voice in code,
tests or comments. Those describe a real person's voice, and git history is public for good. Tests use synthetic signals.
The only numbers about a real voice in this repository are the summary comparisons in the README; please don't add to
them.
`.gitignore` is an allow-list and CI checks the whole history, so a new kind of file also needs a change to both.

## Pull requests

- Each feature gets its own `feature/<name>` branch, taken from the latest `main`. Several can exist side by side.
- Work on a feature happens on `feat/<slug>`, taken from its `feature/<name>` and sent back to that same branch by pull
  request. Once every comment is handled and the review is clean, that pull request may be merged, also by an AI agent.
  Squash it and keep the `Signed-off-by` lines, or use a merge commit whose message has one: the sign-off check on the
  later pull request into `main` covers merge commits too. Nothing checks sign-offs before that, so look at them before
  you merge. To bring a feature branch up to date, run `git fetch origin` and `git merge --signoff origin/main`, not
  GitHub's "Update branch" button. If the merge stops on a conflict, finish it with `git commit -s`.
- A small change can skip the feature branch: take `feat/<slug>` from `main` and open the pull request into `main`.
- Only the maintainer merges into `main`, creates tags and changes repository settings.
- Pull requests from forks go to `main` and can use any branch name except `main`.
- Sign off every commit with `git commit -s`. That adds a `Signed-off-by` line, which certifies the
  [Developer Certificate of Origin](https://developercertificate.org/): you have the right to submit the change under
  this project's MIT licence. To fix commits you forgot, `git rebase --signoff <base>`, where `<base>` is the branch
  yours was taken from.
- `bwe-gate` and `branch-gate` must pass before merging into `main`. A pull request into `feature/<name>` gets only
  `bwe-gate`, and GitHub doesn't enforce it there: wait for it to pass before merging. AI reviewers comment on PRs;
  for `main`, the maintainer decides.

## Issues and labels

The labels are listed in [.github/labels.json](.github/labels.json). When to use which one is described in the
[organization's label standard](https://github.com/synchain-oss/ci-workflows/blob/main/labels/README.md).
Maintainers set the labels, so outside contributors don't need to.

- Every triaged open issue and every open pull request has exactly one `type/` label and one `prio/` label. The standard
  lists the few cases where the priority can wait. A pull request takes both labels from its issue if it has one.
- Maintainers and AI agents who open an issue directly set both labels right away and don't add `status/needs-triage`.
  That one is only for issues that come in through an issue form.
- A review finding that is left for later gets its own issue, with `source/review` as well. A vulnerability doesn't:
  report it privately, see [SECURITY.md](SECURITY.md).
- Don't create labels on GitHub that are not in `.github/labels.json`.
