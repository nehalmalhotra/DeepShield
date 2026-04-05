# Contributing to DeepShield

## Branches

| Branch | Purpose |
|--------|---------|
| `main` | Stable, demo-ready code |
| `develop` | Integration branch — merge PRs here |
| `feat/<name>` | Feature branches |
| `fix/<name>` | Bug fixes |

## Workflow

1. Branch off `develop`: `git checkout -b feat/your-feature develop`
2. Write code + tests
3. Open PR → `develop`
4. At least one teammate reviews before merge
5. `develop` → `main` at milestone checkpoints

## Module Ownership

| Module | Owner Area |
|--------|-----------|
| `ml/` | ML team |
| `cv/` | Computer Vision team |
| `backend/` | Backend team |
| `frontend/` | Frontend team |
| `tests/` | QA team |

## Commit Message Format

```
<type>(<scope>): <short description>

Types: feat | fix | docs | test | refactor | chore
Examples:
  feat(cv): add blink rate analyzer
  fix(backend): handle missing baseline gracefully
  docs(arch): update inference flow diagram
```
