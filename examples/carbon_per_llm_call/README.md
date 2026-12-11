# Carbon per LLM call in Python

These scripts show how to estimate the carbon, energy and water of one LLM API call in Python with the `saef` package. The figures are estimates from published benchmarks and grid data, built from token counts, a model class and a cloud region. Every script runs offline and needs no API key.

```bash
pip install saef
```

## Plain token counts

Model name, input and output tokens, and a cloud region. No response object needed.

```bash
python examples/carbon_per_llm_call/01_from_token_counts.py
```

```text
model gpt-4o (class B), region eu-west-1, factors v3.8.0
CO2e   0.0338 g (high case 0.0527 g)
energy 0.099 Wh
water  0.147 mL
```

## An OpenAI response

Reads the usage block of an OpenAI Chat Completions or Responses object, with cached prompt tokens credited. The script uses a recorded response, so it needs no API key.

```bash
python examples/carbon_per_llm_call/02_openai_response.py
```

```text
tokens: 1000 uncached input, 200 cached input, 250 output
model gpt-4o (class B), region us-east-1, factors v3.8.0
CO2e   0.0351 g (high case 0.0545 g)
energy 0.095 Wh
water  0.230 mL
With the real SDK, pass the object returned by client.chat.completions.create(...) in place of resp.
```

## An Anthropic Messages response

Reads `usage` from an Anthropic Messages object. Cache reads get the cache credit and cache writes count as ordinary input. The script uses a recorded response.

```bash
python examples/carbon_per_llm_call/03_anthropic_response.py
```

```text
tokens: 600 uncached input (cache writes count here), 3000 cache read, 400 output
model claude-3-5-sonnet-20241022 (class B), region eu-west-1, factors v3.8.0
CO2e   0.0605 g (high case 0.0911 g)
energy 0.161 Wh
water  0.239 mL
With the real SDK, pass the object returned by client.messages.create(...) in place of resp.
```

## The LiteLLM callback

With litellm installed the script makes a mocked call and reads the estimate from the callback. Without it, the script prints how to enable the callback and uses the same tracker the callback wraps. The output below is from a run without litellm.

```bash
python examples/carbon_per_llm_call/04_litellm_callback.py
```

```text
litellm is not installed. To enable the callback: pip install litellm saef
then: litellm.callbacks = [SaefLogger(region='eu-west-1')] with SaefLogger from saef.integrations.litellm
model gpt-4o-mini (class A), region eu-west-1, factors v3.8.0
CO2e   0.000376 g (high case 0.000602 g)
energy 0.0012 Wh
water  0.0018 mL
```

## A CSV of calls

Sums the estimates in `calls.csv` per model and per region.

```bash
python examples/carbon_per_llm_call/05_batch_of_calls_csv.py
```

```text
7 calls, factors v3.8.0

model                        calls    g CO2e       Wh  mL water
claude-3-5-sonnet-20241022       2    0.0994    0.285     0.456
claude-opus-4                    1    0.2166    0.588     1.421
gpt-4o                           2    0.0631    0.178     0.328
gpt-4o-mini                      2    0.0345    0.098     0.225

region                       calls    g CO2e       Wh  mL water
eu-west-1                        3    0.1287    0.373     0.555
us-east-1                        4    0.2849    0.775     1.875

total 0.4136 g CO2e, 2.430 mL water
```

## Regions and model classes side by side

The same call (1000 input and 300 output tokens) in three regions and three model classes.

```bash
python examples/carbon_per_llm_call/06_compare_regions_and_models.py
```

```text
1000 input tokens, 300 output tokens per call, factors v3.8.0
model            class      region    g CO2e    high g       Wh  mL water
gpt-4o-mini          A  eu-north-1    0.0026    0.0035    0.031     0.187
gpt-4o-mini          A   eu-west-1    0.0101    0.0160    0.031     0.046
gpt-4o-mini          A   us-east-1    0.0108    0.0171    0.031     0.075
gpt-4o               B  eu-north-1    0.0097    0.0127    0.099     0.597
gpt-4o               B   eu-west-1    0.0338    0.0527    0.099     0.147
gpt-4o               B   us-east-1    0.0359    0.0562    0.099     0.240
claude-opus-4        C  eu-north-1    0.0388    0.0503    0.371     2.238
claude-opus-4        C   eu-west-1    0.1294    0.2000    0.371     0.552
claude-opus-4        C   us-east-1    0.1373    0.2130    0.371     0.898
estimated range across the 9 rows: 0.0026 g to 0.1373 g CO2e per call
```

## What these numbers are

They are estimates, not meter readings. Each figure comes from a model class (A, B or C), the grid intensity of the region and the dataset version printed next to it (SAEF factors). The high case is a conservative bound, shown beside the central estimate. Energy is the facility electricity term and water is the estimate for regions that have a water factor. Model names are matched to a class by pattern, so an unknown name falls to the conservative class C. Cached input tokens carry a lower weight than uncached input. Costs are never computed here.

Method and sources: <https://github.com/guillermollopis/soma-ai-emission-factors>
