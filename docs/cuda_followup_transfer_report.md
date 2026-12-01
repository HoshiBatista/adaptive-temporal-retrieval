# Completed frozen CUDA transfer and family-router comparison

All11 queue jobs finished successfully on2026-12-01,08:25:00–11:09:33 UTC
(11:25–14:09 Moscow),9873.55 seconds. The preregistered source commit is `b6529c7`.
The original v1/Mac artifacts and protocol remain unchanged. No new test447 inference.
Verification: `experiments/verify_cuda_followup.py`, public `verified_manifest.json`.

## Domain results

Each domain uses all3000 queries and its own30000-passage corpus. Main seed1729 only;
no domain tuning or seed selection. The table reports qrel-based nDCG@10, not the native
reference prefix metric. Read all six predeclared contrast families in `transfer.json`.

| Domain | Groups | Zero-shot hybrid | FT hybrid | Full FT CE | Fixed VAR | Family router | Density at matched calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| university | 2962 | 0.172931 | 0.227172 | 0.219532 | 0.230084 | 0.227662 | 0.228168 |
| terms_of_service | 2089 | 0.062361 | 0.092054 | 0.088681 | 0.092929 | 0.092523 | 0.092430 |
| law | 2957 | 0.190506 | 0.254201 | 0.267380 | 0.256286 | 0.255372 | 0.255579 |

| Domain | Contrast | Paired delta | Group98.3333% interval | Positive lower bound |
|---|---|---:|---|---|
| university | P1_dense_finetuning | +0.054241 | [+0.046123,+0.062704] | True |
| university | P4_var_ce | +0.002912 | [+0.000881,+0.004850] | True |
| university | P5_family_router_random | +0.000336 | [-0.000370,+0.001151] | False |
| university | P6_family_router_density | -0.000506 | [-0.001367,+0.000360] | False |
| terms_of_service | P1_dense_finetuning | +0.029693 | [+0.019376,+0.044369] | True |
| terms_of_service | P4_var_ce | +0.000875 | [-0.002215,+0.003287] | False |
| terms_of_service | P5_family_router_random | +0.000068 | [-0.000837,+0.000868] | False |
| terms_of_service | P6_family_router_density | +0.000093 | [-0.000977,+0.001694] | False |
| law | P1_dense_finetuning | +0.063695 | [+0.055554,+0.071507] | True |
| law | P4_var_ce | +0.002085 | [+0.000503,+0.003768] | True |
| law | P5_family_router_random | +0.000554 | [-0.000257,+0.001437] | False |
| law | P6_family_router_density | -0.000206 | [-0.001208,+0.000818] | False |

FT hybrid improves over zero-shot hybrid in all three domains; this supports cross-domain
retrieval transfer within this synthetic benchmark. It does not isolate a temporal skill.
Fixed VAR improves on University and Law after the predeclared three-domain correction;
ToS is inconclusive. Learned family routing establishes neither superiority to random
nor superiority to the feature-only density control at primary budget0.25 in any domain.
Do not choose a different budget because of these observed outcomes. Original P1–P3
and added P4–P6 are retained; correction is within each question across three domains,
not global FWER over all18 tests. ToS has2089 actual bootstrap groups; raw query counts
must not replace grouped uncertainty. All recalls, incremental pair counts and largest
regressions are retained in the aggregate JSON. Mean gains coexist with individual losses
up to0.5 nDCG on University and0.6438 on ToS.

The matched density control uses batch feature-only top-N at the learned call count;
it is not a fixed-threshold online policy. Call-matched comparisons are not cost-matched
because selected families differ in size. Curves at0.10/0.25/0.50 and expected random
quality/cost are in the export; the larger-budget Law result is exploratory.

## Reproduction and safeguards

Protocol: `combined_cuda_protocol.md`; config: `cuda_20261201/t1_combined.json`.
Public aggregates: `experiments/results/cuda_followup_20261201/{transfer,router_analysis}.json`.
Raw ignored predictions and pre-deep decisions were saved before metric computation.
No benchmark labels, archive, reference evaluator or checkpoint choices were modified.
The verifier checks Git source, protocol/config/input hashes, all trained epoch weights,
R2b→R3→VAR dependencies, domain completeness and aggregate-export parity.

Company internal-dev190 was already used for epoch/method selection and router fitting;
validation495 was repeatedly observed. No untouched-confirmation claim for either.
The transfer benchmark shares synthetic generation characteristics; independent real-data
transfer remains unestablished. Unknown valid time is not inferred from insertion time.

Run `uv run --frozen python experiments/verify_cuda_followup.py --output /tmp/followup_verified.json`
against the local ignored artifacts to verify again (choose a new output file).
