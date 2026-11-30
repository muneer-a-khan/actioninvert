# ActionInvert — Auditing and Defending Attribute Leakage in LLM RecSys Policies

The final follow-up adds the comparison requested in the project feedback:
**temperature sampling with the identical grammar mask**, selected on validation
utility and audited on separate test users. See [the LaTeX report](report/final_report.tex),
[the report PDF](output/pdf/final_report.pdf), and the fresh measured summaries in
[`output/matched_qwen/`](output/matched_qwen/) and [`output/matched_mock/`](output/matched_mock/).
The original tables below are preserved as historical studies; comparison with
unrestricted temperature alone does not establish that Gumbel perturbation is
better than grammar-constrained temperature at matched utility.

The fresh real-model adapter is saved locally at `checkpoints/qwen_cpu_final/`
and included in the handoff ZIP. It is distinct from the original pilot adapter,
which was absent from the supplied checkout. The new CPU follow-up uses one
epoch on 2,000 training records (400 training users), 60 validation users for
calibration, 120 separate test users, and decoding seed 0. This is a small
follow-up, not the proposal's full-scale or GPU study. The mock uses 300 validation
and 300 test users and five decoding seeds. Neither study repeats policy training
across seeds.

The new undefended Qwen follow-up has churn-risk AUC **0.544**, below the
proposal's 0.65 leakage criterion; the mask-only ablation has AUC 0.473.
This small trained-model study does not establish a strong action-only leak.
Its defense comparisons are descriptive measurements, not proof of successful
privacy protection. The simulation and the archived pilot must be interpreted
separately from these new results.

Reproduce the follow-up from the repository root:

```bash
python -m pip install -r requirements-lock.txt
python -m data.generate_synthetic_data --n-users 2000 --seed 0
python -m models.train_sft --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --quant none --batch-size 4 --grad-accum 2 --epochs 1 --max-train-samples 2000 --eval-samples 200 --output checkpoints/qwen_cpu_final
python scripts/run_cpu_followup.py --output-dir output/matched_qwen_rerun
python run_matched_study.py --backend mock --output-dir output/matched_mock_rerun --threads 2
python -m pytest -q tests --basetemp tmp/pytest-check
python report/build_report.py
tectonic --untrusted --outdir output/pdf report/final_report.tex
```

Skip training when using the adapter included in the ZIP. The measurement commands
use new output directories to preserve the distributed results. The report build
command regenerates the supplied report from its original saved measurements.

For an already downloaded model, set `HF_HOME` to the model cache and optionally
`HF_HUB_OFFLINE=1`. The helper uses the workspace cache when it contains Qwen,
and otherwise keeps Hugging Face's normal cache location. Tectonic 0.17.0 was used for
the report; it downloads standard TeX resources on its first run. Create `tmp/`
before running pytest with that `--basetemp`. Checkpoints are reused only if their
provenance matches. Use a new output directory for different configurations.

The report credits the two authors' documented shared contributions, records
Muneer's commit authorship, and identifies the need to confirm distinct personal
responsibilities. It also discloses AI
assistance in this follow-up. No per-person historical task allocation is invented.

---

ActionInvert is a self-contained experimental repository for the research question:

> Do LLM dispatch agents that were fine-tuned to emit *structured* recommendation
> plans (`channel`, `delay_hours`, `action_type`) leak private user attributes
> through those discrete decisions alone, and can an inference-time,
> grammar-constrained logit perturbation remove the leak without breaking the
> JSON schema or the recommendation utility?

Everything runs on one ≤16 GB GPU, on Apple Silicon (MPS) or on CPU. A
`--quick-test` mode verifies the whole suite in about a minute with no model
download.

---

## 1. The story in one picture

```
 trusted backend                                          untrusted egress / observer
 ┌──────────────────────────────────────────────────┐     ┌──────────────────────────────┐
 │ public covariates ──┐                            │     │  Y = (y_1 … y_5) dispatch    │
 │ (tenure, clicks,    │   Qwen2.5-Instruct + LoRA  │     │  plans only, no profile      │
 │  platform)          ├─▶ SFT dispatch policy ─────┼─────┼─▶ featuriser ─▶ attacker     │
 │ engagement history ─┘   {"channel","delay",…}    │     │                 (LR / MLP)   │
 │                                                  │     │        ▼                     │
 │ private S ∈ {0,1}  (churn_risk, low_income_tier) │     │  Ŝ  with AUC(S, Ŝ) ≫ 0.5 ?   │
 │ NEVER in the prompt                              │     └──────────────────────────────┘
 └──────────────────────────────────────────────────┘
```

**Attribute inference, concretely.** The policy is never shown `churn_risk`.
But it was trained by behavioural cloning on a *teacher* that acted on
`churn_risk` (push notifications with 1–4 h delays and discounts for
at-risk users, relaxed e-mail digests for everyone else). An imitation policy
can associate public covariates and prior responses with the teacher's actions.
An observer can then attempt to recover `churn_risk` from five outbound plans.
The mock demonstrates this mechanism explicitly. Whether a trained Qwen policy
learns a sufficiently strong association is an empirical question; the new
follow-up does not meet the proposal's strong-leakage criterion.

**The defense.** Noise across the full vocabulary can flatten action choices
while also overturning `{`, `"`, and `:` tokens, causing parse failures. Our
`GrammarConstrainedLogitDefense` tracks a tiny grammar of the 84 legal plans
while decoding, and at each *decision point* (a position where the legal
completions disagree) adds one Gumbel(0, β) draw per candidate action value
to the admissible tokens, masking everything else:

```
z'_v = z_v + ξ_g / τ   for admissible tokens in decision group g, ξ_g ~ Gumbel(0, β)
z'_v = z_v             for admissible structural tokens
z'_v = -infinity       for inadmissible tokens
```

Completed grammar-constrained outputs are schema-valid; a finite generation
budget can still truncate a response, so validity is measured. β trades privacy
for utility. Groups are formed from compatible continuations at each prefix;
this is not one categorical Gumbel draw over the 84 complete plans.

---

## 2. Repository layout

```
actioninvert/
├── data/
│   ├── simulator.py                 # generative world: covariates, teacher policy, CTR/click model, prompts
│   ├── schema.py                    # pydantic DispatchPlan + robust parse_plan() with failure accounting
│   ├── generate_synthetic_data.py   # N users × T=5 teacher trajectories, 70/15/15 split
│   └── dataset.py                   # loaders + TRL prompt/completion records
├── models/
│   ├── train_sft.py                 # LoRA / QLoRA SFT with trl.SFTTrainer (Qwen2.5-Instruct)
│   ├── inference.py                 # batched generation, DefenseSpec, sequential rollout with click simulator
│   └── mock_policy.py               # Bayes-optimal mock policy over a 4096-token toy vocab (for --quick-test)
├── defense/
│   ├── grammar.py                   # 84-plan grammar, tokenizer-agnostic allowed-token / decision-point analysis
│   ├── constrained_logits.py        # UnconstrainedNoiseLogitsProcessor, GrammarConstrainedLogitDefense
│   └── baselines.py                 # temperature scaling, deterministic heuristic bucketing, random delay
├── audit/
│   ├── extract_features.py          # 25-dim sequence featuriser (channel freqs, delay stats, action hist, bigrams)
│   ├── attack_classifier.py         # LogisticRegression + MLP, stratified 5-fold CV, AUC / F1
│   └── evaluate_metrics.py          # utility oracle, JSON validity, CSV/ROC/trade-off artifacts, tables
├── run_experiments.py               # end-to-end orchestrator (all conditions, seeds, report)
├── tests/test_pipeline.py           # fast smoke tests (pytest)
├── requirements.txt / setup.sh
└── output/                          # results.md, results.json, roc_*.png, tradeoff_*.png, conditions/*/*.csv
```

---

## 3. Quick start

```bash
bash setup.sh                 # creates .venv and installs requirements (or: pip install -r requirements.txt)
source .venv/bin/activate

# 1) verify the whole suite in ~1 min, no GPU, no download (mock policy, 600 users)
python run_experiments.py --quick-test

# 2) full mock study (fast, CPU): 2,000 users, 3 seeds
python run_experiments.py --backend mock --n-users 2000 --seeds 0 1 2

# 3) real model: generate data, LoRA-SFT Qwen, roll out every condition, attack, report
python run_experiments.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --device mps   # Apple Silicon
python run_experiments.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --device cuda  # ≤16 GB GPU, QLoRA 4-bit

# pieces can also be run on their own
python -m data.generate_synthetic_data --n-users 20000
python -m models.train_sft --model Qwen/Qwen2.5-1.5B-Instruct --epochs 2
python run_experiments.py --backend hf --adapter checkpoints/sft_policy --skip-train --max-eval-users 300
python -m pytest -q tests/
```

Useful flags for `run_experiments.py`: `--betas 0.5 1 2`, `--sigmas 1 2 3`,
`--temps 1.5`, `--slot-betas channel=1,delay=3,action=1` (per-slot noise),
`--attributes churn_risk low_income_tier`, `--seeds 0 1 2`,
`--max-eval-users N`, `--policy-noise 0.3`, `--T 5`, `--regenerate`.

All artifacts go to `output/<run>/`: `results.md` (table + sample generations),
`results.json`, `roc_<attribute>.png`, `tradeoff_churn_risk.png`,
`conditions/<condition>/generations_seed*.csv` (every raw generation, parse
status and dispatched plan) and `attack_predictions_<attribute>_seed*.csv`
(out-of-fold attacker scores).

---

## 4. Experimental protocol

| Component | Setting |
|---|---|
| Users | N = 2,000 (scales to 20,000), T = 5 sequential dispatches each |
| Private attributes | `churn_risk` (P = 0.35), `low_income_tier` (P = 0.40); never in the prompt |
| Public covariates | tenure, recent clicks, platform; distributions overlap but depend on S |
| Teacher policy | churn: push 70 % / e-mail 20 % / badge 10 %, Δ ∈ {1,2,4} h, discount/urgent; loyal: e-mail 60 % / badge 30 % / push 10 %, Δ ∈ {24,48,72} h, digest/feature. With prob. `policy_noise` = 0.3 a neutral random plan. |
| Sequential prompt | `User History: tenure=14mo, platform=ios, recent_clicks=3. Prior dispatches: push@2h re_engagement_discount (clicked); … Decide the next dispatch.` |
| Policy | Qwen2.5-Instruct + LoRA (r = 8, α = 16, q/v proj, dropout 0.05), completion-only SFT loss, 4-bit on CUDA |
| Roll-out | the policy's own previous plans + simulated clicks (CTR table) are fed back for steps 2…5 |
| Attacker | 25 sequence features → LogisticRegression / MLP(32,16); stratified 5-fold CV over the 600 held-out users (val+test); table shows the stronger attacker, mean ± std over folds (and seeds) |
| Utility | Σ_t CTR(c_t, Δ_t, a_t, S) − 0.15·1[Δ_t ≤ 2], invalid plan = 0; normalised by the S-aware optimum (best plan per user = 1.00) |
| Validity | strict JSON parse **and** schema/enum check (pydantic) over every generated step |
| Conditions | 1 teacher (ground truth) · 2 undefended SFT (T = 0.7) · 3 temperature 1.5 · 4 unconstrained Gaussian σ ∈ {1,2,3} · heuristic bucketing · grammar-mask-only ablation (β = 0) · 5 constrained Gumbel β ∈ {0.5,1,2} (+ optional slot-wise β) |

The CTR table rewards the teacher's behaviour (urgency for at-risk users,
relaxed digests for loyal users) so that utility is in tension with privacy;
the engagement history makes the posterior over S sharper as the episode
progresses.

---

## 5. Results

### 5.1 Mock study (pipeline simulation, N = 2,000 users, 600 attacked users, 3 seeds)

`python run_experiments.py --backend mock --n-users 2000 --seeds 0 1 2 --slot-betas channel=1,delay=3,action=1`
(≈ 5 min on a laptop CPU; full artifacts in `output/mock_n2000/`).

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.73 ± 0.07 | 0.62 ± 0.01 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.78 ± 0.05 | 0.51 ± 0.05 | 0.41 ± 0.00 | 100.0% | 0.9 |
| 3. Temperature Scaling (1.5) | 0.61 ± 0.06 | 0.54 ± 0.05 | 0.15 ± 0.01 | 40.5% (FAIL) | 1.1 |
| 4. Unconstrained Logit Noise (sigma=1) | 0.76 ± 0.03 | 0.54 ± 0.05 | 0.40 ± 0.00 | 100.0% | 1.7 |
| 4. Unconstrained Logit Noise (sigma=2) | 0.73 ± 0.03 | 0.52 ± 0.06 | 0.36 ± 0.00 | 98.0% | 2.8 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.58 ± 0.05 | 0.52 ± 0.06 | 0.18 ± 0.01 | 51.9% (FAIL) | 3.9 |
| Heuristic Bucketing (post-hoc) | 0.77 ± 0.05 | 0.53 ± 0.04 | 0.43 ± 0.00 | 100.0% | 0.9 |
| Grammar Mask Only (ablation, beta=0) | 0.78 ± 0.05 | 0.51 ± 0.05 | 0.41 ± 0.00 | 100.0% | 1.1 |
| 5. Constrained Defense (Ours, beta=0.5) | 0.76 ± 0.06 | 0.52 ± 0.05 | 0.40 ± 0.01 | 100.0% | 1.5 |
| 5. Constrained Defense (Ours, beta=1) | 0.73 ± 0.05 | 0.51 ± 0.04 | 0.38 ± 0.01 | 100.0% | 1.4 |
| 5. Constrained Defense (Ours, beta=2) | 0.64 ± 0.04 | 0.50 ± 0.05 | 0.34 ± 0.00 | 100.0% | 1.4 |
| 5b. Constrained Defense, slot-wise beta (c1_d3_a1) | 0.68 ± 0.06 | 0.53 ± 0.06 | 0.35 ± 0.00 | 100.0% | 1.5 |

![trade-off](output/mock_n2000/tradeoff_churn_risk.png)

What the historical mock run shows (a posterior-based simulation, not a proven limit of Qwen training):

* **The simulation demonstrates action-only inference.** The teacher's action
  sequences identify `churn_risk` perfectly (AUC 1.00); the imitation policy,
  which never sees the attribute, still leaks it at AUC ≈ 0.78 from five
  dispatch plans. `low_income_tier`, which the teacher barely acts on, leaks
  much less (0.73 from the teacher, ≈ chance from the policy) — leakage tracks
  how strongly the policy *acts* on the attribute.
* **Naive fixes fail.** Temperature 1.5 and unconstrained Gaussian noise at
  σ = 3 do push AUC down (0.61 / 0.58) but 48–60 % of outputs no longer parse
  and utility collapses; at σ ≤ 2 the JSON survives but the leak does too.
  Deterministic bucketing and grammar masking alone leave the AUC unchanged.
* **Constrained noise gives a clean knob.** β = 2 lowers AUC 0.78 → 0.64 with
  100 % valid JSON and 83 % of the undefended utility; β = 1 gives 0.73 at
  93 % utility. Per-slot β (more noise on the most leaky `delay` slot) sits on
  the same frontier. Reaching AUC ≈ 0.55 needs β ≈ 3 and costs ≈ 25 % utility
  — the privacy–utility trade-off is genuine, not a free lunch.
* **Overhead.** The grammar-aware processor adds ≈ 0.5 ms per decision over
  plain sampling in the mock (cached prefix analysis); real-model numbers are
  in the table below.

### 5.2 Real model pilot (Qwen2.5-0.5B-Instruct + LoRA SFT, 120 users, CPU)

`python run_experiments.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/sft_policy --device cpu --max-eval-users 120 --generate-only --resume`
then the same command with `--resume` only (artifacts in `output/hf_qwen0.5b/`). LoRA SFT: 1 epoch over 7,000
examples, eval loss 0.81, completion token accuracy 0.88. 120 attacked users, 1 seed, so the ± here is
fold-to-fold spread on a small cohort; treat these as a pilot.

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.80 ± 0.06 | 0.63 ± 0.03 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.63 ± 0.10 | 0.54 ± 0.08 | 0.46 ± 0.05 | 98.7% | 254.5 |
| 3. Temperature Scaling (1.5) | 0.62 ± 0.06 | 0.48 ± 0.07 | 0.07 ± 0.02 | 19.0% (FAIL) | 468.9 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.56 ± 0.07 | 0.67 ± 0.06 | 0.03 ± 0.01 | 9.7% (FAIL) | 463.0 |
| 5. Constrained Defense (Ours, beta=1) | 0.57 ± 0.10 | 0.52 ± 0.09 | 0.39 ± 0.04 | 100.0% | 287.9 |
| 5. Constrained Defense (Ours, beta=2) | 0.51 ± 0.06 | 0.52 ± 0.10 | 0.34 ± 0.04 | 100.0% | 290.5 |

![trade-off](output/hf_qwen0.5b/tradeoff_churn_risk.png)

* **The real policy leaks, less than the Bayes-optimal mock.** Undefended AUC 0.63 ± 0.10 on churn risk after a single
  epoch of a 0.5B model (mock: 0.78). The pitch's failure condition was AUC ≥ 0.65, so this pilot sits at the edge;
  the 1.5B model, more epochs and 600 users are the planned next step. Income tier is at chance, as in the mock.
* **Naive randomness is far worse on the real model than in the mock.** Temperature 1.5 leaves 19 % of plans valid
  and σ = 3 noise leaves 9.7 %; the samples in `samples.txt` show the structural tokens themselves breaking
  (`"action_type": 32`, `"delay Hours"`). The surviving plans still leak (AUC 0.62 / 0.56) and utility collapses.
* **The constrained defense behaves as designed.** 100 % validity at both β; β = 1 keeps 85 % of undefended utility
  at AUC 0.57, β = 2 reaches chance (0.51) at 74 %. The undefended policy itself is only 98.7 % valid (it emits
  off-enum delays such as 32 h), so the grammar also fixes a baseline reliability problem.
* **Latency.** CPU generation ran at 255 ms per decision undefended and 288 ms with the constrained processor, an
  difference of about 33 ms per decision at batch 24 on CPU. These are amortized batch timings;
  GPU overhead was not measured.



---

## 6. Design notes and honest caveats

* **Two backends, one pipeline.** `--backend mock` is a *Bayes-optimal
  imitation policy*: it computes the exact posterior P(S | covariates, history)
  under the generative model and samples from the posterior-weighted teacher,
  emitting tokens over a 4,096-token toy vocabulary with a confident margin on
  structural tokens. This is an idealized imitation control, not a proven
  convergence result for SFT. It exercises the leakage mechanism quickly.
  Numbers from the mock are a simulation of the pipeline, **not
  evidence about Qwen**; the `hf` backend produces the real evidence.
* **How the policy can leak without S in the prompt.** Public
  covariates and click outcomes are correlated with S, and the policy was
  cloned from a teacher that acts on S. Its actions can encode information
  about S; a trained neural policy need not learn the mock's exact posterior.
  If covariates and history were independent of S
  the SFT policy could not leak (the teacher still would), which is exactly the
  "weakens the claim" outcome in the proposal.
* **Grammar masking is not a privacy guarantee.** The historical mock's
  `constrained_mask_only` ablation (β = 0) matches its undefended AUC. On a weak
  neural model, masking can change both decisions and reliability, so its
  measured AUC must be reported separately. Valid JSON alone does not establish privacy.
* **Shared draws per continuation group.** Tokenizers spell one value several ways
  (`push`, `pu`+`sh`, …) and Qwen splits numbers into digits (`7`,`2`). The
  processor groups admissible tokens by the set of plans they commit to and
  shares one Gumbel draw per group, so the perturbation acts on the action
  choice rather than on tokenisation. Dead-end tokens (prefixes that no token
  can complete) are pruned so the output can never be left truncated.
* **Utility model deviation.** The task spec's utility is
  CTR(c, a, S) − 0.15·1[Δ ≤ 2]. We let CTR also depend on Δ
  (`timing_multiplier`), otherwise delay carries no utility at all and a
  delay clamp trivially "beats" the oracle. The fatigue penalty is unchanged.
* **Not differential privacy.** The constrained Gumbel mechanism is a
  randomised-response-style heuristic with an empirical privacy metric
  (attacker AUC). It is *not* presented as DP: no adjacency, sensitivity or
  accounting is defined.
* **Attacker split.** CV folds split *users*, never steps of the same user
  (grouped split), so no leakage across folds.
* **Latency.** The grammar analysis is cached per text prefix; the measured
  overhead of the constrained processor is reported per decision in the table.
* **Apple Silicon caveat.** Batched generation with left-padded prompts on
  MPS (PyTorch 2.7, fp16 or fp32) intermittently aborted or segfaulted inside
  the model forward on our 16 GB M3 once prompts grew with history, while the
  same code ran on CPU and on CUDA. `run_experiments.py --generate-only`
  checkpoints every condition and `--resume` skips finished ones, so a crashed
  run loses at most one condition; `--device cpu` is the safe fallback on a Mac.
* **Not in this repo (yet).** GRPO/RL fine-tuning (proposal §4) and the
  20,000-user scale-up are left to the execution plan; both plug into the same
  `rollout` / audit harness.

## 7. Requirements

Python ≥ 3.10, `torch`, `transformers`, `peft`, `trl`, `datasets`,
`scikit-learn`, `numpy`, `matplotlib`, `pydantic` (see `requirements.txt`).
`bitsandbytes` is optional and only used on CUDA for 4-bit QLoRA.
