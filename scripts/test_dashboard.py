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

# Every experiment must draw.
at.sidebar.radio[0].set_value("Performance").run()
for option in list(at.button_group[0].options):
    at.button_group[0].set_value(option).run()
    failed |= bool(at.exception)
    print(f"{'FAIL' if at.exception else 'ok':5} experiment {getattr(option, 'content', option)} {[e.value for e in at.exception] or ''}")

# An old season has no tyre data and no hosted laps. The page must still work.
at.sidebar.radio[0].set_value("Races").run()
at.selectbox[0].set_value(1985).run()
failed |= bool(at.exception)
print(f"{'FAIL' if at.exception else 'ok':5} races in 1985 {[e.value for e in at.exception] or ''}")

# The assistant without an API key must still find the right race.
at.sidebar.radio[0].set_value("Ask").run()
at.chat_input[0].set_value("Who won the 2021 Abu Dhabi Grand Prix?").run()
answer = " ".join(m.value for m in at.markdown)
ok = not at.exception and "Winner: Max Verstappen" in answer
print(f"{'ok' if ok else 'FAIL':5} assistant search mode" + ("" if ok else f"  {[e.value for e in at.exception]} {answer[:200]}"))
sys.exit(1 if failed or not ok else 0)
