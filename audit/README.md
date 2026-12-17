# The grade stayed the same. The actions changed.

One run made a different decision on the very first turn of a hard incident. By the end, **every score component matched**. If all you kept was the final grade, you would have missed the fork entirely.

SevZero is a simulator for diagnosing service outages. Its [original results](../README.md#results) left an awkward question. The base model and the version trained with group relative policy optimization (GRPO) had the same mean score to four decimal places. Did the training change anything the benchmark could see?

[Try the interactive example](demo.html) by downloading the raw HTML and opening it in a browser. Everything runs in that file. The two experiments below are measurements. The example at the end is a teaching model with invented costs.

## Look inside the tie

The published results had scores and model aliases, but no per-turn decisions or exact adapter revisions. A later replay paired the base 8B checkpoint with the public primary GRPO adapter on the same nine cases. The simulator ran in process with greedy decoding, the original prompt builder and action parser, and the original evaluation history window.

| Replay check | Observation |
| --- | --- |
| Final score tied | 9 of 9 pairs |
| At least one parsed action differed | 4 of 9 pairs |
| Turns parsed | 194 of 194 for each checkpoint |
| Distinct action types used | One, `restart_service` |

An action includes its arguments. Two runs can both restart a service and disagree about **which** service to restart. Even counting action types would have concealed those differences.

There was a second check on whether the adapter was active. On five observation prompts, enabling it changed the last-token logits on all five. Disabling it restored the base logits exactly. Yet the greedy output on those prompts stayed the same. Weight changes, token choices, actions and final grades each answer a different question.

The replay used 4-bit NF4 weights and FP16 compute. The original evaluator requested BF16. The replay verifies that an active adapter can produce the observed ties. It cannot establish exactly which revision the original job loaded, or that training improved decisions.

## Try to score well without diagnosing anything

A separate self-audit ran **300 incidents per difficulty** through simulator 0.0.0. Each policy faced the same cases. This experiment used full-history grading, so compare policies within this table. The nine-case replay above used a different grading window.

The blind policy could see service status, error rates, legal targets and whether a previous version existed. It tried available rollbacks first. On unhealthy services ordered by error rate, it tried clearing a cache where available, changing configuration and restarting, skipping previously attempted action–target pairs. It never inspected logs or requested diagnostics. This is a deliberately simulator-specific script.

The other two policies supplied anchors. One did nothing. The privileged reference used the simulator's hidden state to choose repairs. It can still miss a resolution, so its score is a useful comparison point rather than a guaranteed maximum.

| Difficulty | Idle mean | Blind mean | Reference mean | Gap captured (95% interval) | Blind resolutions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Easy | 0.5109 | 0.8530 | 0.9529 | 77.40% (73.28–81.35%) | 228/300 |
| Medium | 0.7496 | 0.9237 | 0.9785 | 76.04% (70.82–81.29%) | 229/300 |
| Hard | 0.6250 | 0.8108 | 0.9019 | 67.11% (62.63–71.84%) | 47/300 |

For each tier, calculate `(mean blind − mean idle) / (mean reference − mean idle)`. Using all cases in each tier and giving each tier equal weight yields **73.52%**. The intervals above come from 2,000 paired bootstrap resamples within each tier. The aggregate download supports recalculating the point estimates only.

The hard tier makes the distinction concrete. The script captured **67.11% of the gap** while resolving **15.67% of incidents**. Partial recovery earned credit. Reporting only the gap would make a poor incident responder look much more useful.

Why could a blind policy earn so much? In a separate check of the same simulator, when a single legal rollback target was available before the repair target had been named, it predicted the eventual reference repair target in **316 of 316** eligible episodes. A task-and-phase baseline got **30 of 316**. The action menu itself carried information. That finding does not tell us how much of the blind policy's score came from this shortcut, or whether a trained model used it.

## Design a test that can tell two decisions apart

Give two services the same symptom after a release. One has a regression. The other has a shared queue spike. A version split can distinguish them. The [offline example](demo.html) lets you change the decisions and inspect the consequences.

| Illustrative strategy | Healthy at minute four | Disrupted service-minutes | Check cost | Total cost ↓ |
| --- | ---: | ---: | ---: | ---: |
| Roll back both | 2/2 | 5 | 0 | 5 |
| Wait on both | 2/2 | 5 | 0 | 5 |
| Compare versions, roll back only the regression | 2/2 | 2 | 2 | 4 |

Here the grade asks only whether each service is healthy at the deadline. The actual simulator grades more than that. This simplified rule makes the failure easy to see. A lucky guess can even beat a careful check on one pair. If a check costs more than 1.5 points per service, the informed strategy loses its advantage over always rolling back. Both the evidence and its price matter.

For a stronger benchmark, keep the intervention and the inaction trajectory paired. Log the observation, parsed action and arguments, whether it executed, and the resulting state. Test whether changing **only the evidence** changes the decision in the right direction. Count needless interventions and missed repairs separately. A policy that never acts can avoid causing damage while leaving every urgent case unresolved.

## Run three new incidents

From a fresh clone, use Python 3.11 or newer. No packages, model downloads or server are required.

```sh
git clone https://github.com/mist-ic/SevZero.git
cd SevZero
python -B -m audit.run_examples
```

[The example runner](run_examples.py) turns the ASCII bytes of `SevZero` into a fixed integer for [scenario generation](../server/scenarios.py). It creates one fresh incident per tier and starts each policy from a separate, identical reset. Only the simulator gets the fault specification. The blind policy gets public service observations, the legal menu and its own attempted repairs. Both runs use the [original grader](../server/grader.py) with the entire action history.

| Public example | Idle | Blind | Blind outcome | Repair attempts |
| --- | ---: | ---: | --- | ---: |
| Easy | 0.7640 | 0.9850 | Resolved in 1 step | 1 |
| Medium | 0.4291 | 0.4989 | Timed out after 20 steps | 14 |
| Hard | 0.4640 | 0.8477 | Timed out after 50 steps | 8 |

These are three local examples measured with CPython 3.12, separate from the 900-case study. Two details explain why the grade deserves scrutiny.

- On easy, the script tried a configuration change with an empty key. The [simulator's matching rule](../server/simulator.py#L533-L564) accepts a substring of the broken key. The empty string is a substring of every nonempty key. The script resolved this case without identifying the setting.
- On hard, the final fraction of services meeting their objectives was 0.9091. Recovery carries 70% of the grade. The other 30% is split equally between action and time efficiency. The script earned substantial partial credit even though the incident timed out.

These examples make the behavior inspectable. Three cases cannot estimate how frequently either effect occurs.

## Reproduce the arithmetic

In the same checkout, run the aggregate calculator and both sets of checks.

```sh
python -B audit/reproduce.py
python -B -m unittest discover -s audit -p "test_*.py"
```

Open `audit/demo.html` directly for the interactive version. [The calculator](reproduce.py) reads the same embedded JSON as the page. The tier fields `idle`, `blind` and `oracle` are sums of grades in units of 0.0001. Subtracting totals before division avoids rounding the displayed means.

The calculator reprints the aggregate replay counts, computes the tier ratios and evaluates the invented incident pair. [The tests](test_reproduce.py) check those calculations and run the three public examples. The package contains no original per-incident traces or model weights. It cannot rerun the two historical experiments or independently reconstruct their confidence intervals.

[Original submission and team credits](../README.md#original-submission) · [Simulator](../server/simulator.py)
