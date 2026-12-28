"""Open each corrected dashboard, run it on the thesis data and check the headline result."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def app_folder(monkeypatch):
    """`streamlit run` puts the app's folder on the import path; AppTest does not."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield
    for name in ("engine", "nengine"):
        sys.modules.pop(name, None)


def load(path, timeout):
    sys.path.insert(0, str((ROOT / path).parent))
    return AppTest.from_file(str(ROOT / path), default_timeout=timeout).run()


def run(path, button):
    app = load(path, 300)
    assert not app.exception
    next(b for b in app.button if button in b.label).click()
    app.run()
    assert not app.exception and not app.error
    return app


def text(app):
    return "\n".join(m.value for m in [*app.markdown, *app.success])


def test_planning_buddy():
    app = run("3_planning_buddy/corrected/app.py", "Run")
    assert "8,760" in text(app)
    assert "5000.00 MW" in text(app) and "10.949 %" in text(app) and "267.35" in text(app)
    app.multiselect[0].set_value([0, 2000])
    app.run()
    assert "5000.00 MW" in text(app), "results should stay when a chart control changes"


def test_profit_buddy():
    app = run("4_profit_buddy/corrected/napp.py", "Run now")
    assert "8,760" in text(app)
    assert "595.00 MW" in text(app) and "100.6%" in text(app) and "201,678,9" in text(app)
    slice_input = next(n for n in app.number_input if n.label.startswith("Slice at Wind"))
    slice_input.set_value(1000.0)
    app.run()
    assert "595.00 MW" in text(app), "results should stay when a slice changes"


@pytest.mark.parametrize("path", ["3_planning_buddy/as_submitted/app.py", "4_profit_buddy/as_submitted/napp.py"])
def test_submitted_dashboards_open(path):
    assert not load(path, 60).exception
