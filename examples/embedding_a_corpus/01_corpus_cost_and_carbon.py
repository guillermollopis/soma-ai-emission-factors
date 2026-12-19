"""Cost and estimated footprint of embedding a corpus plus a month of queries. Prices are arguments. Runs offline."""
import argparse

import saef


def price(text):
    name, sep, usd = text.partition("=")
    if not (name and sep and usd):
        raise argparse.ArgumentTypeError("write MODEL=USD_PER_MILLION_INPUT_TOKENS, for example text-embedding-3-small=0.02")
    try:
        return name, float(usd)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{usd!r} is not a number of USD per million input tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--price", type=price, action="append", required=True, metavar="MODEL=USD_PER_1M",
                   help="list price per million input tokens, read at the provider's own page. "
                        "saef publishes factors and no prices, so there is no default. Repeat for each model")
    p.add_argument("--corpus-tokens", type=int, default=10_000_000, help="input tokens embedded once (default 10000000)")
    p.add_argument("--query-tokens-per-month", type=int, default=1_000_000,
                   help="input tokens of the queries embedded each month (default 1000000)")
    p.add_argument("--months", type=int, default=1, help="months of query traffic to add (default 1)")
    p.add_argument("--region", default="eu-west-1", help="cloud region id, or global for the global average")
    a = p.parse_args()

    queries = a.query_tokens_per_month * a.months
    total = a.corpus_tokens + queries
    rows = [(name, usd, saef.estimate_modality(model=name, unit="input_tokens", unit_count=total, region=a.region))
            for name, usd in a.price]

    print(f"SAEF dataset {rows[0][2].version}, region {rows[0][2].region_id}")
    print(f"corpus {a.corpus_tokens:,} tokens embedded once + {a.query_tokens_per_month:,} query tokens x {a.months} "
          f"month{'' if a.months == 1 else 's'} = {total:,} input tokens")
    print("Costs come from the prices you passed. Carbon comes from the dataset's model type and class for the name.")
    print()
    print(f"{'model':<26}{'USD/1M':>8}{'corpus USD':>12}{'query USD':>11}{'total USD':>11}"
          f"{'Wh':>10}{'g CO2e':>9}  {'class':<9}class band g CO2e")
    for name, usd, e in rows:
        print(f"{name:<26}{usd:>8.2f}{usd * a.corpus_tokens / 1e6:>12.2f}{usd * queries / 1e6:>11.2f}"
              f"{usd * total / 1e6:>11.2f}{e.energy_wh:>10.2f}{e.kg_co2e * 1000:>9.2f}  {e.model_class:<9}"
              f"{e.kg_co2e_low * 1000:.2f} to {e.kg_co2e_high * 1000:.0f}")
    print()
    print("The class band is the dataset's class range of GPU energy at the central overhead, not a confidence interval.")
    print("No amortised training term is charged for this model type. Disclose it as excluded.")


if __name__ == "__main__":
    main()
