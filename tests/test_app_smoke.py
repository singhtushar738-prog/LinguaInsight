"""Headless smoke tests: every Streamlit page must render without exceptions."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SUBPAGES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "pages").glob("*.py"))
PAGES = ["app.py"] + SUBPAGES


def _open_page(page: str, timeout: int = 300) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=timeout).run()
    if page != "app.py":
        at = at.switch_page(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _open_page(page)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _classical_available() -> bool:
    from config import settings
    return settings.CLASSICAL_LR_PATH.exists()


@pytest.mark.skipif(not _classical_available(), reason="classical model not trained")
def test_single_review_interaction():
    from config import settings
    at = _open_page("pages/1_Single_Review_Analysis.py")
    at.text_area(key="single_text").set_value("Ce produit est excellent, je le recommande !")
    at.multiselect[0].set_value([settings.MODEL_LR])
    at.button[-1].click().run()     # "Analyse sentiment"
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Detected language" and m.value == "French" for m in at.metric)


@pytest.mark.skipif(not _classical_available(), reason="classical model not trained")
def test_bulk_sample_interaction():
    from config import settings
    at = _open_page("pages/2_Bulk_Review_Analysis.py", timeout=600)
    at.radio[0].set_value("Use the sample test-set file").run()
    at.multiselect[0].set_value([settings.MODEL_LR])
    at.button[0].click().run()      # "Start batch analysis"
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert "bulk_results" in at.session_state
    assert len(at.session_state["bulk_results"]) >= 20
