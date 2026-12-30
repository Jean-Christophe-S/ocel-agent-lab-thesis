.PHONY: backend-dev backend-test backend-lint frontend-dev frontend-build frontend-lint

backend-dev:
	cd backend && python -m uvicorn app.main:app --reload

backend-test:
	cd backend && python -m pytest

backend-lint:
	cd backend && python -m ruff check .

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

frontend-lint:
	cd frontend && npm run lint
