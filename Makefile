.PHONY: validate train deploy monitor test features api

validate:
	python src/validate.py

features:
	python src/features.py

train:
	python src/train.py

deploy:
	docker compose build api && docker compose up -d api

monitor:
	python monitoring/drift_check.py

test:
	pytest -q

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
