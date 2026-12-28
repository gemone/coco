---
name: Bug report
about: Report a defect in coco with a reproduction and evidence
title: "[bug] "
labels: bug
---

## Summary

<!-- One or two sentences: what is broken and where. -->

## Reproduction

<!-- Exact command, configuration, and environment (OS, Python version, coco commit SHA). -->

- Command:
  ```bash
  ```
- Config / profile:
  ```yaml
  ```
- Environment: OS, Python version, coco commit SHA (`git rev-parse HEAD`)

Steps:

1.

## Expected vs actual behavior

**Expected:**

<!-- What should happen. -->

**Actual:**

<!-- What happens instead, including error output. -->

## Evidence

<!-- Logs/output with secrets redacted, file:line references, and the affected package. -->

- Logs / output:
  ```text
  ```
- References: `packages/<package>/src/...:<line>`
- Affected package: `packages/<package>/`

## Suggested fix (optional)

<!-- If you have a direction, describe it here. -->

## Minimal regression-test hint

<!-- One small test that fails now and passes after the fix. No test matrices or broad suites. -->

## Checklist

- [ ] I searched existing issues and this is not a duplicate.
- [ ] No secrets (API keys, tokens, credentials) are present in logs or configuration.
