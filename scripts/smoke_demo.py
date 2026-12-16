"""Smoke test for the Streamlit demo with the real models, as Streamlit Community Cloud would run it.
Prints the answer to one question and fails if the app raises. Run with /usr/bin/time -v to see peak memory."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py")

at = AppTest.from_file(APP, default_timeout=600).run()
assert not at.exception, at.exception
at.chat_input[0].set_value("What is the cash price for a knee MRI at Parkland?").run()
assert not at.exception, at.exception
answer = " ".join(m.value for m in at.markdown)
print(answer[:600])
assert "$" in answer, "no price in the answer"
at.text_input[0].set_value("colonoscopy").run()
assert not at.exception and len(at.dataframe) == 1
print("demo smoke test passed")
