"""Render every dashboard page headlessly and fail on any exception.

Usage:  python scripts/test_dashboard.py   (needs streamlit, pandas, pyarrow)
"""
import os
import sys

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "dashboard", "app.py")

at = AppTest.from_file(APP, default_timeout=60).run()
pages = at.sidebar.radio[0].options
failed = False
for page in pages:
    at.sidebar.radio[0].set_value(page).run()
    errors = [e.value for e in at.exception]
    infos = [i.value for i in at.info]
    status = "FAIL" if errors else ("EMPTY" if infos else "ok")
    print(f"{status:5} {page}" + (f"  {errors or infos}" if status != "ok" else ""))
    failed |= bool(errors or infos)
sys.exit(1 if failed else 0)
