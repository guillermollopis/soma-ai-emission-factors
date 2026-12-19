import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((ROOT / "examples" / "carbon_per_llm_call").glob("0*.py"))

# Examples whose whole output is pinned, so a dataset release that moves a figure fails here.
PINNED = {
    "sci_for_ai_score/01_consumer_score.py": (
        ["--model-class", "C", "--region", "eu-central-1"],
        """SAEF dataset 3.8.3, model class C, region eu-central-1
R basis: 1,000,000 billed tokens = 302,465 effective tokens (0.302465 effective per billed, default input share, no cache credit)
O and M are charged on effective tokens. Training is charged on billed tokens and sits outside the consumer score.

functional unit (R)                      O  embodied  construction         M       SCI  SCI high  unit
per million billed tokens           0.0911    0.0037        0.0016    0.0053    0.0964    0.1573  kg CO2e
per request of 1,500 tokens         0.1366    0.0055        0.0024    0.0079    0.1445    0.2359  g CO2e
per workflow of 40,000 tokens       3.6438    0.1466        0.0640    0.2106    3.8544    6.2907  g CO2e

consumer SCI per 10^9 billed tokens: 96.4 kg CO2e (high case 157.3 kg)
provider boundary, reported apart: training 0.0128 kg CO2e per million billed tokens
""",
    ),
    "embedding_a_corpus/01_corpus_cost_and_carbon.py": (
        ["--corpus-tokens", "10000000", "--query-tokens-per-month", "1000000", "--months", "1",
         "--region", "eu-west-1", "--price", "text-embedding-3-small=0.02", "--price", "text-embedding-3-large=0.13",
         "--price", "voyage-4-lite=0.02", "--price", "gemini-embedding-2=0.20"],
        """SAEF dataset 3.8.3, region eu-west-1
corpus 10,000,000 tokens embedded once + 1,000,000 query tokens x 1 month = 11,000,000 input tokens
Costs come from the prices you passed. Carbon comes from the dataset's model type and class for the name.

model                       USD/1M  corpus USD  query USD  total USD        Wh   g CO2e  class    class band g CO2e
text-embedding-3-small        0.02        0.20       0.02       0.22      6.06     1.83  E-small  0.30 to 172
text-embedding-3-large        0.13        1.30       0.13       1.43    170.55    51.37  E-large  6.25 to 1494
voyage-4-lite                 0.02        0.20       0.02       0.22      6.06     1.83  E-small  0.30 to 172
gemini-embedding-2            0.20        2.00       0.20       2.20    170.55    51.37  E-large  6.25 to 1494

The class band is the dataset's class range of GPU energy at the central overhead, not a confidence interval.
No amortised training term is charged for this model type. Disclose it as excluded.
""",
    ),
}


def test_examples_found():
    assert len(EXAMPLES) == 6


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_runs_offline(script):
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    grams = [float(m) for m in re.findall(r"([0-9]+\.[0-9]+) g", r.stdout)]
    assert grams and max(grams) > 0


@pytest.mark.parametrize("rel", sorted(PINNED), ids=lambda rel: rel.split("/")[0])
def test_pinned_example_output(rel):
    args, expected = PINNED[rel]
    r = subprocess.run([sys.executable, str(ROOT / "examples" / rel), *args], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == expected


@pytest.mark.parametrize("rel", sorted(PINNED), ids=lambda rel: rel.split("/")[0])
def test_pinned_output_is_in_the_readme(rel):
    readme = (ROOT / "examples" / rel).parent / "README.md"
    assert PINNED[rel][1] in readme.read_text(encoding="utf-8")
