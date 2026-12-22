"""Start the Streamlit app headlessly and click through every page.
Skipped automatically when train.py has not been run yet."""
import pytest

import config

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

pytestmark = pytest.mark.skipif(
    not config.model_path("A").exists(), reason="Run `python train.py` first to create saved models.")

APP_FILE = str(config.PROJECT_ROOT / "app.py")  # absolute: AppTest resolves relative paths from this file
PAGES = ["Home Dashboard", "Data Explorer", "Model Training & Comparison",
         "Prediction Playground", "Model Insights"]


def test_every_page_renders_without_exception():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    assert not at.exception
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


def test_playground_prediction_flow():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Prediction Playground").run()
    next(b for b in at.button if b.label.startswith("Unseen")).click().run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception and not at.error
