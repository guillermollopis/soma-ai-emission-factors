# Verification

SAEF is a public dataset of estimated carbon and water factors for AI inference. This page describes the public checks that re-run on it automatically, so a buyer or auditor can see the results without paying for an audit.

## What runs and how often

A GitHub Actions workflow ([`verify.yml`](.github/workflows/verify.yml)) runs every Monday, on every push to `main`, and on demand. Each run downloads the published Zenodo deposit for SAEF v3.7.0 (version DOI [10.5281/zenodo.24785467](https://doi.org/10.5281/zenodo.24785467)) straight from Zenodo, runs the checks below, and writes the result table to the run's summary page. The badge in the README shows whether the latest run passed. Anyone can open the run log.

The checks are implemented in [`scripts/verify_deposit.sh`](scripts/verify_deposit.sh). The workflow calls that one script, so a local run and the public run do the same thing.

## The checks

Counts are from the run of 2026-12-03 against v3.6.0. A check passes only with zero failures. The counts change between versions, so they are recorded, not required.

| Check | What it proves, in plain English | Result | Count |
|---|---|---|---|
| A14 | The files downloaded are the files published under the DOI (each matches the checksum Zenodo records) | Pass | 64 files |
| A1 | The generator's own sanity checks pass: known values, the idle-and-utilisation identity, backward compatibility with the earlier definitions, water inputs for 17 regions | Pass | 408 back-compat cells, plus named checks |
| A2 | Every detailed table and lookup table agrees with the factor file | Pass | 558 checks |
| A3 | The modality factors (embeddings, image, speech, video and so on) can be rebuilt from their declared sources | Pass | 101 rows |
| A4 | Rebuilding the tables with the published scripts gives the published files: 9 factor CSVs byte-identical, the numbers file equal to within 1e-12 relative | Pass | 9 of 9 CSVs |
| A5 | The reference calculator's self-test passes. It reads only the published CSVs and carries no factor values of its own | Pass | 619 checks, 0 failed |
| A6 | Independent end-to-end scenarios (cloud model identifiers, regions, worked examples) reproduce from the deposited files alone | Pass | 764 checks, 0 failed |
| A10 | The CSVs in this repository, which the `saef` Python package ships, equal the deposit's CSVs | Pass | 11 files |
| A8 | The `saef` package's test suite passes, including a test that its answers equal the deposit calculator's to 1e-9 | Pass | 2146 tests |

## Re-run it yourself

```bash
git clone https://github.com/guillermollopis/soma-ai-emission-factors && cd soma-ai-emission-factors
python3 -m pip install pytest
bash scripts/verify_deposit.sh
```

It needs Python 3.9 or later, `pytest` and a network connection (about 50 MB from Zenodo, under a minute). It runs everything in a temporary folder and prints the same table. To check a local copy of the deposit instead, add `--deposit <folder>`.

## What this does not prove

- It shows that the dataset can be reproduced from its declared sources and is internally consistent. It does not show that the factors equal any provider's real energy use. Providers do not publish energy per request, so every SAEF figure is an estimate built from public inputs.
- It is not an external audit or a certification.
- It checks the published v3.7.0 deposit and the code in this repository. It does not check the third-party sources themselves, such as grid intensity series, beyond what the deposit records about them.

The method is described in the peer-reviewed paper: Sustainable Production and Consumption 70, 320-347, [doi:10.1016/j.spc.2026.11.003](https://doi.org/10.1016/j.spc.2026.11.003).

## Known open items

1. **OpenRouter top-150 coverage check is skipped.** Part of check A6 compares the model mapping against the 150 most-used models on OpenRouter. It needs a raw OpenRouter file that is third-party data and is not redistributed in the deposit, so the check prints `SKIPPED` and the run still passes. The run summary lists the skip every time. The check has been run by the authors where the file exists.
2. **48 printed numbers in the 2026 paper differ from v3.6.0 and later.** They are in the paper's seat and Tier 2b case study and the worked example. v3.6.0 changed the reasoning multiplier from 25 to 3 (documented in [CHANGELOG.md](CHANGELOG.md)), which moves those figures. No per-token text factor is affected.
3. **Wording in the frozen Zenodo release notes.** The v3.6.0 release notes and the deposit CHANGELOG.md of v3.6.0 and v3.7.0 describe the reasoning multiplier as "measured". It is derived from token counts in open reasoning traces. The repository changelog has the correct wording, and the next dataset version will correct the release notes. The deposit is frozen, so the old wording stays in that version.
