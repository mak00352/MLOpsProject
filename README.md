# MLOpsProject

GitHub Repository: https://github.com/mak00352/MLOpsProject

## Objective
Build an end-to-end MLOps pipeline for heart disease prediction using the UCI Heart Disease dataset.

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
python -m src.train
pytest tests/ -q
uvicorn api.main:app --reload
```

## Deliverables
- Code
- requirements.txt
- Dockerfile
- tests
- GitHub Actions workflow
- Kubernetes manifests
- screenshots
- report
