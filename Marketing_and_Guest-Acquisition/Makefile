PYTHON ?= python
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: setup data train optimize api ui test verify

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m playwright install chromium

data:
	$(PYTHON) -c "from src.api.service import Service; from src.core.schemas import DataRequest; print(Service().generate(DataRequest()))"

train:
	$(PYTHON) -c "from src.api.service import Service; from src.core.schemas import TrainRequest; print(Service().train(TrainRequest())['uplift'])"

optimize:
	$(PYTHON) scripts/run_e2e_pipeline.py

api:
	$(PYTHON) src/api/app.py

ui:
	$(PYTHON) -m streamlit run src/ui/streamlit_app.py

test:
	$(PYTHON) -m pytest tests -q -p no:cacheprovider

verify: test optimize
	$(PYTHON) scripts/verify_playwright.py
