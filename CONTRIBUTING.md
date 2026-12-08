# Contributing Guidelines

Thank you for contributing to the **Automated Defect Detection** mini project! Please follow these conventions so all 5 team members can work in parallel without conflicts.

## Branch Naming

- Feature / implementation branches: `feature/<name>` (e.g., `feature/data-preprocessing`, `feature/baseline-models`)
- Documentation / paper branches: `docs/<name>` (e.g., `docs/paper-and-proposal`)

## Commit Style

Use Conventional Commits format:

```text
<type>: <short message>
```

Common types:
- `feat`: new feature, model, or pipeline module
- `fix`: bug fix
- `docs`: documentation, README, or paper updates
- `chore`: setup, configs, dependencies, or maintenance
- `refactor`: code cleanup without changing behavior
- `test`: adding or updating verification scripts/tests

Example:
```text
feat: add MVTec AD dataset loader and image transforms
```

## Pull Request Workflow

1. Pull the latest `main` before branching:
   ```powershell
   git checkout main
   git pull origin main
   git checkout -b feature/<name>
   ```
2. Make small, focused commits and push your branch:
   ```powershell
   git push -u origin feature/<name>
   ```
3. Open a **Pull Request** targeting `main`.
4. **PR review requirement:** Every PR requires **at least 1 teammate review** and approval before merging into `main`.
5. Never push directly to `main`, never force-push (`git push --force`), and never commit datasets, `.venv/`, or model weight files (`*.pt`, `*.pth`, `*.ckpt`).
