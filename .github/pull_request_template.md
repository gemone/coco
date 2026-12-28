## Summary

<!-- What changes and why, in a few sentences. -->

## Linked issue

Ref #<n>

<!-- Use `Closes #<n>` only after every acceptance criterion of the issue is verified. -->

## Changes

<!-- List the concrete changes by package or area. -->

## Verification

<!-- Commands run and their results. -->

```bash
uv run ruff check packages tests
uv run pyright
uv run lint-imports
uv run pytest -q
```

## Tests

<!-- One minimal regression test covering the change. No test bloat. -->

## Risk / security impact

<!-- What could break, and any security or permission implications. -->

## Docs / configuration impact

<!-- Updated docs, new or changed configuration keys, or "none". -->

## Conventional title check

- [ ] Title matches `type(scope): summary`
  - Types: `fix`, `feat`, `refactor`, `docs`, `test`, `chore`
  - Scope: package or area (e.g. `tools`, `agent`, `compaction`, `monitor`, `tui`, `shells`)

## Checklist

- [ ] All checks are green.
- [ ] No labels were removed.
- [ ] The scope matches the linked issue.
