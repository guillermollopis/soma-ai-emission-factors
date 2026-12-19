# Embedding a corpus, cost and carbon

This script sizes one RAG index: the tokens of a one-off corpus embedding plus the query tokens of each month, the estimated energy and CO2e of those tokens from the `saef` package, and a cost column computed from prices you pass in. The footprint figures are estimates from published benchmarks and grid data, not measurements. The script runs offline and needs no API key.

```bash
pip install saef
```

## The run

```bash
python examples/embedding_a_corpus/01_corpus_cost_and_carbon.py \
  --corpus-tokens 10000000 --query-tokens-per-month 1000000 --months 1 --region eu-west-1 \
  --price text-embedding-3-small=0.02 --price text-embedding-3-large=0.13 \
  --price voyage-4-lite=0.02 --price gemini-embedding-2=0.20
```

```text
SAEF dataset 3.8.3, region eu-west-1
corpus 10,000,000 tokens embedded once + 1,000,000 query tokens x 1 month = 11,000,000 input tokens
Costs come from the prices you passed. Carbon comes from the dataset's model type and class for the name.

model                       USD/1M  corpus USD  query USD  total USD        Wh   g CO2e  class    class band g CO2e
text-embedding-3-small        0.02        0.20       0.02       0.22      6.06     1.83  E-small  0.30 to 172
text-embedding-3-large        0.13        1.30       0.13       1.43    170.55    51.37  E-large  6.25 to 1494
voyage-4-lite                 0.02        0.20       0.02       0.22      6.06     1.83  E-small  0.30 to 172
gemini-embedding-2            0.20        2.00       0.20       2.20    170.55    51.37  E-large  6.25 to 1494

The class band is the dataset's class range of GPU energy at the central overhead, not a confidence interval.
No amortised training term is charged for this model type. Disclose it as excluded.
```

Arguments: `--price MODEL=USD_PER_1M`, repeated once per model and required, `--corpus-tokens`, `--query-tokens-per-month`, `--months` and `--region`.

## Why the prices are arguments

The `saef` package publishes emission factors and no prices. It has no price table, it does not track list prices, and a price printed in a repository goes stale without anyone noticing, so there is no default price here and the script will not run without one. The four prices in the command above are list prices per million input tokens read at the providers' own pages on 19 December 2026, from <https://developers.openai.com/api/docs/pricing>, <https://docs.voyageai.com/docs/pricing> and <https://ai.google.dev/gemini-api/docs/pricing>. Re-read them before you reuse the command, and keep the date you read them next to the figure. Discounts, free token allowances and batch rates are not modelled here either, and they move the bill more than the model choice does.

## What the carbon column is

Text embedding is its own model type in the dataset, not a small chat model, so a per-token chat factor does not transfer to an encoder. The dataset maps a model name to the `embedding_text` type and to one of two classes, E-small for a compact encoder and E-large for an LLM-based embedder, from the published size, the price tier recorded when the row was built, or the model lineage. The mapping is an assignment, not a provider disclosure, and the reason is in `warnings` on every result. An unknown name takes the conservative larger class. No amortised training term is charged for this model type, so disclose training as excluded.

The class band is the dataset's class range of GPU energy at the central overhead. It is wide because no provider publishes energy for an embedding endpoint, so the band is the state of the evidence rather than a confidence interval, and it is not a plus or minus around the central value.

The boundary is the embedding call. The vector database that stores the result, the reranker, the generation step that answers the query and the client are all outside these figures. The region is an assumption unless the provider states where the request ran, and water is available for the 18 regions that have a water factor, on `water_ml`.

## What these numbers are

They are estimates, not meter readings. Each value comes from a model type, a class, the grid intensity of the region and the dataset version printed next to it. Keep the index build and the query traffic apart, because a re-index is a spike and the queries are the run rate, and write the dataset version next to any figure you publish. SOMA AI estimates carbon and tracks cost, and the method behind these factors is published in Sustainable Production and Consumption 70 (2026) 320 to 347, doi 10.1016/j.spc.2026.11.003.

Method and sources: <https://github.com/guillermollopis/soma-ai-emission-factors>
