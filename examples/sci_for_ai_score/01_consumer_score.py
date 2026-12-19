"""SCI for AI consumer-boundary score for an LLM feature, per functional unit. Estimates, runs offline."""
import argparse

import saef


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-class", default="C", help="SAEF text class: A, B or C (default C)")
    p.add_argument("--region", default="eu-central-1",
                   help="cloud region id, ISO-3 country code, eGRID subregion, eu-27, or global for the global average")
    p.add_argument("--tokens-per-request", type=int, default=1500, help="billed tokens of one request (default 1500)")
    p.add_argument("--tokens-per-workflow", type=int, default=40000,
                   help="billed tokens of one agent workflow, summed over its model calls (default 40000)")
    a = p.parse_args()

    basis = saef.estimate(tokens=1_000_000, model_class=a.model_class, region=a.region)
    print(f"SAEF dataset {basis.version}, model class {basis.model_class}, region {basis.region_id}")
    print(f"R basis: {basis.billed_tokens:,.0f} billed tokens = {basis.effective_tokens:,.0f} effective tokens "
          f"({basis.effective_tokens / basis.billed_tokens:.6f} effective per billed, default input share, no cache credit)")
    print("O and M are charged on effective tokens. Training is charged on billed tokens and sits outside the consumer score.")
    print()

    units = [
        ("per million billed tokens", 1_000_000, "kg CO2e", 1.0),
        (f"per request of {a.tokens_per_request:,} tokens", a.tokens_per_request, "g CO2e", 1000.0),
        (f"per workflow of {a.tokens_per_workflow:,} tokens", a.tokens_per_workflow, "g CO2e", 1000.0),
    ]
    print(f"{'functional unit (R)':<32}{'O':>10}{'embodied':>10}{'construction':>14}{'M':>10}{'SCI':>10}{'SCI high':>10}  unit")
    for label, tokens, unit, scale in units:
        e = saef.estimate(tokens=tokens, model_class=a.model_class, region=a.region)
        t = e.terms_kg_co2e
        o = t["electricity"]
        m = t["embodied"] + t["construction"]
        high = e.kg_co2e_high_case - t["training"]
        print(f"{label:<32}{o * scale:>10.4f}{t['embodied'] * scale:>10.4f}{t['construction'] * scale:>14.4f}"
              f"{m * scale:>10.4f}{(o + m) * scale:>10.4f}{high * scale:>10.4f}  {unit}")

    t = basis.terms_kg_co2e
    sci = t["electricity"] + t["embodied"] + t["construction"]
    print()
    print(f"consumer SCI per 10^9 billed tokens: {sci * 1000:.1f} kg CO2e "
          f"(high case {(basis.kg_co2e_high_case - t['training']) * 1000:.1f} kg)")
    print(f"provider boundary, reported apart: training {t['training']:.4f} kg CO2e per million billed tokens")


if __name__ == "__main__":
    main()
