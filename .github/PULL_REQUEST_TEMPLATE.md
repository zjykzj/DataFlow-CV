## Summary

<!-- What this PR changes and why -->

## Related issue

Closes #

## Spec-first (SDD)

- [ ] Affected specs in `specs/` updated to the target state before code (version bumped per spec rules)
- [ ] Cross-file scan done (CLAUDE.md, README, other specs) for references to the changed contract
- [ ] Implementation verified against the spec; affected spec files listed in the commit body

## Checklist

- [ ] Quality gates pass: `pytest && ruff check dataflow tests samples && ruff format --check dataflow tests samples && mypy dataflow`
- [ ] CHANGELOG.md updated under `[Unreleased]` for user-visible changes
- [ ] Bilingual docs mirrored (README ↔ README.zh-CN, docs/en ↔ docs/zh) if user-visible
