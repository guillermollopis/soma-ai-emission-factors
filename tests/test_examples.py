import re
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples" / "carbon_per_llm_call").glob("0*.py"))


def test_examples_found():
    assert len(EXAMPLES) == 6


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_runs_offline(script):
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    grams = [float(m) for m in re.findall(r"([0-9]+\.[0-9]+) g", r.stdout)]
    assert grams and max(grams) > 0
