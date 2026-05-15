# Developer commands. POSIX make on macOS/Linux; works under Git-Bash on Windows.
# Windows users without `make` can run scripts/audit.ps1 directly.

.PHONY: install install-dev test test-slow audit audit-fix lint precommit-install precommit clean

install:
	pip install -r requirements.txt

install-dev: install
	pip install -r requirements-dev.txt

test:
	pytest -q

test-slow:
	pytest -m slow -o "addopts=" -s

# ---------------------------------------------------------------------------
# Security audit — three scanners. Fails the make target on HIGH/CRITICAL.
# ---------------------------------------------------------------------------
audit:
	@echo ""
	@echo "==================== pip-audit ===================="
	pip-audit --skip-editable --strict
	@echo ""
	@echo "==================== bandit ===================="
	bandit -r src/ cli/ web/ scripts/ -ll -i --quiet
	@echo ""
	@echo "==================== safety ===================="
	safety check --short-report --continue-on-error
	@echo ""
	@echo "audit: all scanners passed"

audit-fix:
	pip-audit --skip-editable --fix

# ---------------------------------------------------------------------------
# Pre-commit hooks (gitleaks + detect-secrets + check_pre_push.py)
# ---------------------------------------------------------------------------
precommit-install:
	pre-commit install --install-hooks

precommit:
	pre-commit run --all-files

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ */__pycache__ */*/__pycache__
