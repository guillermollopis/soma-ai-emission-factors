# SCI for AI consumer score in Python

This script computes a consumer-boundary SCI for AI score for an LLM feature with the `saef` package, split into the terms the package returns and reported per functional unit. The figures are estimates from published benchmarks and grid data, not measurements. The script runs offline and needs no API key.

```bash
pip install saef
```

## The score, per functional unit

Model class and region come from arguments, so the same script covers a frontier-class model in Germany and a small model on the global-average grid.

```bash
python examples/sci_for_ai_score/01_consumer_score.py --model-class C --region eu-central-1
```

```text
SAEF dataset 3.8.3, model class C, region eu-central-1
R basis: 1,000,000 billed tokens = 302,465 effective tokens (0.302465 effective per billed, default input share, no cache credit)
O and M are charged on effective tokens. Training is charged on billed tokens and sits outside the consumer score.

functional unit (R)                      O  embodied  construction         M       SCI  SCI high  unit
per million billed tokens           0.0911    0.0037        0.0016    0.0053    0.0964    0.1573  kg CO2e
per request of 1,500 tokens         0.1366    0.0055        0.0024    0.0079    0.1445    0.2359  g CO2e
per workflow of 40,000 tokens       3.6438    0.1466        0.0640    0.2106    3.8544    6.2907  g CO2e

consumer SCI per 10^9 billed tokens: 96.4 kg CO2e (high case 157.3 kg)
provider boundary, reported apart: training 0.0128 kg CO2e per million billed tokens
```

Arguments: `--model-class` (A, B or C), `--region` (a cloud region id, an ISO-3 country code, an eGRID subregion, `eu-27`, or `global`), `--tokens-per-request` and `--tokens-per-workflow`, the billed tokens of one request and of one agent workflow summed over its model calls.

## The billed-to-effective conversion, written out

A provider bills input, cached input and output tokens, and those three do not carry the same inference load. The dataset charges electricity, embodied hardware and data-centre construction on effective tokens and the amortised training term on billed tokens, so a score has to say which basis it used. The basis line prints both: one million billed tokens at the default input share and no cache credit is 302,465 effective tokens, a ratio of 0.302465. A score per token with no stated basis cannot be set beside anyone else's. Pass an input and output split, or `use_case`, to `saef.estimate` when you know the shape of your traffic.

## What the specification is, in our words

The Green Software Foundation published SCI for AI, a specification for reporting the carbon of AI systems that builds on ISO/IEC 21031:2024, the SCI standard. A score is total emissions divided by a functional unit R. The total is operational emissions, the energy drawn times the carbon intensity of the grid that served it, plus embodied emissions, the share of hardware manufacture allocated to the work. The specification separates two personas with two separate scores, a provider that trains, deploys or retires a model and a consumer that integrates a model into a system or operates that system, and it suggests functional units per persona, per token or per workflow execution for a consumer and per FLOP, per training token or per billion parameters for a provider. It rules out reducing a score with offsets or other market-based measures, and it does not define any conformity assessment, so a score is a computation you document rather than a badge somebody issues.

Specification and discussion: <https://github.com/Green-Software-Foundation/sci-ai>. Standard page: <https://greensoftware.foundation/standards/sci-ai/>. Read the text for yourself before you publish a score, because it moves between branches.

## What SAEF supplies and what the specification leaves to the implementer

| Part of the score | Where it comes from here |
|---|---|
| E, the energy | SAEF class factors, facility Wh per effective token for text classes A, B and C |
| I, the carbon intensity | SAEF grid factors per cloud region, country, eGRID subregion or the global average |
| M, embodied emissions | SAEF embodied hardware and data-centre construction per effective token |
| The token basis | The dataset's billed-to-effective conversion, printed in the output |
| A conservative bound | The high case in the right-hand column, central energy at the conservative overhead |
| Training | Charged on billed tokens and reported apart, because it sits in the provider boundary |

The specification gives the formula, the personas and the functional units. It names no data source for E, I or M, so the numbers have to come from published factors you can cite by version. It also leaves the following to the implementer.

- Which functional unit to report, and for an agent feature what counts as one workflow execution.
- The rest of the consumer boundary. Token factors cover the inference call. A gateway, a vector store, observability, storage and the client side have to come from your own telemetry.
- The materiality criteria for anything you exclude, and the justification you publish with them.
- Where the region comes from, since a provider often does not say which region served a request.
- The wording of the claim, because there is no certification to point at.

## What these numbers are

They are estimates, not meter readings. Each value comes from a model class (A, B or C), the grid intensity of the region and the dataset version printed next to it. A class factor is a central estimate for a class, not a reading from the model you called, so the high case belongs next to it in any report. Six significant digits are arithmetic rather than evidence, and the inputs support about two. SOMA AI estimates carbon and tracks cost, and the method behind these factors is published in Sustainable Production and Consumption 70 (2026) 320 to 347, doi 10.1016/j.spc.2026.11.003.

Method and sources: <https://github.com/guillermollopis/soma-ai-emission-factors>
