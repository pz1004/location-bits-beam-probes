# How many location bits match a second receive-beam probe?

This repository replays public DeepSense 6G roadside measurements to ask whether a short GPS message can save one receive-beam probe and what it adds when the receiver uses both probes. The vehicle and receiver share a road-segment map. The original radio comparator uses zero location bits, probes the same two training-selected beams on each target, and keeps the stronger measurement. A miss is a power loss **greater than 3 dB** relative to the strongest of 64 beams in that sweep. The receivers are scored on the same eligible targets.

## Findings

| One probe with two GPS bits vs. two fixed radio probes | Test sweeps | Equal-frequency GPS misses | Learned GPS misses | Fixed radio misses |
|---|---:|---:|---:|---:|
| Scenario 2 · same-epoch GPS · 9 released pass groups | 778 | 299 | 323 | 448 |
| Scenario 34 · earlier GPS · 8 passes | 810 | 168 | 162 | 75 |

- **Scenario 2.** One bit first beat fixed radio by observed count (426 and 427 misses). Two bits first met the prespecified rule for both encoders, a simultaneous upper 95% limit at or below zero for GPS minus radio. Both encoders won on all nine held-out passes. Only Scenario 2 retained a match after adjustment across seven recordings. [Pass counts](experiments/location_crossover/results/pass_misses.csv) · [Adjusted results](experiments/location_crossover/familywise_review.csv)
- **Blind Scenario 34.** The first 23 available passes trained the policies. Earlier GPS determined the commands for the last eight before test RF was opened. Learned GPS incurred 87 excess misses, or +10.74 percentage points. The nominal simultaneous pass-bootstrap interval was [+3.74, +17.75] and the conservative conditional interval was [−98.14, +100]. Only the two-bit road maps were tested blind. [Blind scores and intervals](experiments/location_crossover/scenario34_results/score/results.json)
- **Scenario 34 payload and map geometry, retrospective.** On the same 810 targets, neither one-probe road map matched the fixed pair by observed count through six bits. A two-dimensional GPS cell map first beat the fixed pair at three bits (68 vs. 75 misses) and the tracker at four (35 vs. 63). The simultaneous 95% intervals were −0.86 [−12.14, +10.41] and −3.46 [−14.73, +7.82] percentage points, respectively. No map or budget met the confidence rule. Removing pass 30 changed the three-bit advantage over fixed radio from seven saves to 28 excess misses. The full-coordinate neural reference missed three sweeps. [Misses by budget](experiments/location_crossover/scenario34_payload/results/summary.csv) · [Pass totals](experiments/location_crossover/scenario34_payload/results/passes.csv) · [Simultaneous contrasts](experiments/location_crossover/scenario34_payload/results/contrasts.csv)
- **Using both probes, retrospective.** With two probes each, learned GPS had fewer observed misses than validation-selected radio in eight of eight recordings. Equal-frequency GPS won seven and tied one. Only Scenario 8 cleared the adjusted superiority rule, against fixed radio. On the 1,664 same-epoch sweeps outside design-shared locations, one-probe GPS incurred 49 / 9 more misses than selected radio, while guided two-probe GPS saved 83 / 145 (equal-frequency / learned). In earlier-GPS Scenario 34, guided learned GPS missed 51/810 versus 63/810 for tracking, yet had higher mean loss, 1.05 vs. 0.88 dB. [Guided comparisons](experiments/location_crossover/guided_probes/results/inference/contrasts.csv) · [Paired uncertainty and site sensitivity](experiments/location_crossover/receiver_comparison/results/)
- **Challenging the previous winner, retrospective.** With two probes and separate RF histories, both GPS-guided trackers recorded fewer misses than their matched trackers in all eight recordings. Each matched tracker uses the best training-selected constant order of two challengers from its encoder’s four-beam menu. Both GPS-guided trackers also beat validation-selected radio under the nominal eight-recording-adjusted rule in Scenarios 4 and 8. In Scenario 4, equal-frequency and learned GPS missed 77 and 76 of 403 versus 112 for full-codebook tracking. Their adjusted 95% intervals were [−15.07, −2.30] and [−15.32, −2.55] percentage points. [Frozen rules](experiments/location_crossover/hybrid_challenger/results/freeze.json) · [Pass results](experiments/location_crossover/hybrid_challenger/results/passes.csv) · [Paired intervals](experiments/location_crossover/hybrid_challenger/results/contrasts.csv)
- **Power convention, retrospective.** Subtracting half the weakest beam power in each sweep at scoring preserved the first observed and confidence-based Scenario 2 budgets (one and two bits). In Scenario 34 it raised the one-probe learned/fixed miss counts from 162/75 to 226/131. The stateless learned guided pair went from 51/63 against tracking to 95/89. The learned hybrid went from 51/63 to 98/89. These are sensitivity results with the original commands, on the same 810 targets. [Policy counts and classification changes](experiments/location_crossover/power_correction/results/policies.csv) · [Hybrid sensitivity](experiments/location_crossover/power_correction/results/hybrid_contrasts.csv)
- **Moving the fitted policies across recordings.** With earlier GPS, learned minus fixed radio was −2.81 pp [−10.12, +4.50] in 32→33 and +9.33 pp [+1.26, +17.39] in 33→32 (nominal simultaneous 95% intervals). Neither direction met the radio-match rule. Giving each pass equal weight changed the forward estimate to +0.44 pp. The reciprocal tests reuse the same two recordings at a different receiver position from Scenario 34. [Forward scores](experiments/location_crossover/transfer_32_33/results/results.json) · [Reverse scores](experiments/location_crossover/transfer_33_32/results/results.json) · [Weighting sensitivity](experiments/location_crossover/transfer_asymmetry/results/pass_weight_sensitivity.csv)
- **How many messages name the actions, post hoc.** Four of the 16 frozen guided maps use only two distinct unordered beam pairs. One bit reproduced every stronger-beam power for learned GPS in Scenario 3, both encoders in Scenario 4 and equal-frequency GPS in Scenario 8. These maps saved 39, 36, 44 and 113 misses, respectively, against the best of 2,016 fixed pairs in hindsight. Scenarios 3 and 4 share a receiver location. With **one probe** and a fixed decoder, beating every fixed pair on the recorded cohorts required two bits in Scenarios 2, 5, 6 and 8. [Action codebooks and outcomes](experiments/location_crossover/guided_probes/recoding_results/) · [All fixed pairs](experiments/location_crossover/all_pairs_review.csv)

Scenarios 2 and 8 each shared a receiver location with a design recording. With equal weight per same-epoch recording, the two guided encoders reduced 3 dB misses against selected radio by 7.58 and 10.02 percentage points. The nominal pass-bootstrap intervals excluded zero for both. The independent-pass bounds allowed effects of either sign. The bootstrap conditions on the fitted policies and can undercover with few passes. The original blind bound used the committed commands. The retrospective bound for adaptive radio allows its commands to vary with earlier powers. Probe counts and relative power loss were measured. A deployment claim about time saved would also require message delivery, switching and dwell times. [Pooled comparisons](experiments/location_crossover/receiver_comparison/results/pooled.csv)

Across the seven same-epoch recordings, random-effects estimates for the GPS-guided tracker versus its matched tracker were −11.28 and −12.56 percentage points for equal-frequency and learned GPS. The marginal 95% prediction intervals for a further comparable recording included zero, at [−27.06, +4.49] and [−30.73, +5.61]. In the blind Scenario 34 one-probe test, the pass-level *t* sensitivity also included zero for learned GPS minus fixed radio, at [−0.22, +21.71] percentage points. The original bootstrap and conservative intervals remain the prespecified analyses. [Pass-level and between-recording checks](experiments/location_crossover/pass_sensitivity/results/)

In a retrospective comparison of two-bit policies across the eight recordings, a larger share of sweeps with peak-to-median beam power at or below 3 dB was associated with a less favorable GPS-minus-radio miss difference. For one GPS probe versus fixed radio, the Spearman correlations were 0.83 and 0.79 (equal-frequency and learned). For the GPS-guided tracker versus the matched tracker they were 0.93 and 0.88. In Scenario 2 all 125 net learned one-probe saves arose above 3 dB. In Scenario 34, the same encoder incurred 54 excess misses at or below 3 dB and 33 above. The grouping uses held-out RF. The permutation comparisons are descriptive, and Scenarios 3 and 4 share a receiver coordinate. [Net saves and paired outcomes by stratum](experiments/location_crossover/recording_selectivity/results/strata.csv) · [Exact correlations and sensitivity checks](experiments/location_crossover/recording_selectivity/results/correlations.csv)

## Verify the archive offline

Run from the checkout root on Linux or a POSIX system with Python 3.11. The reference run used Linux, Python 3.11.18 and NumPy 2.2.6. Only installation requires network access.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.location_crossover.reproduce
```

The verifier checks original code, policy and action digests, reconciles the beam-profile table to the common target IDs, and regenerates the primary comparisons, guided intervals, paired loss estimates, recording and receiver-location sensitivities, and all 16 action codebooks. It also rebuilds the power-correction and matched-challenger results from the archived powers and checks the two transfer pass summaries. It repeats the retrospective Scenario 34 history-versus-beam-40 check (61 vs. 62 misses on 267 sweeps). Outputs are temporary and discrepancies stop the replay. For the primary counts and both blind interval families as JSON, run `python -m experiments.location_crossover.verify_archive`.

To reproduce the stratified counts and all four recording-level correlations directly from archived sweep IDs, run `python -m experiments.location_crossover.recording_selectivity.replay --output runs/recording-selectivity`. Compare the three CSVs with `diff -r experiments/location_crossover/recording_selectivity/results runs/recording-selectivity`. Positive net saves count fewer GPS misses. Positive GPS-minus-reference percentage points count more GPS misses. The exact two-sided permutations use unrounded recording rates and give each recording equal weight.

The statistical sensitivity replay checks the archived Bonferroni-adjusted pass-level *t* intervals, random-effects means and prediction intervals, and joint coverage in 10,000 eight-pass studies from each transfer recording. Run it separately with `python -m experiments.location_crossover.pass_sensitivity.replay --check`. To keep the results of the action-code and paired-outcome checks, choose fresh output directories.

```sh
python -m experiments.location_crossover.guided_probes.action_codes --output runs/guided-codes
python -m experiments.location_crossover.receiver_comparison.replay --output runs/receiver-comparison
diff -r experiments/location_crossover/guided_probes/recoding_results runs/guided-codes
diff -r experiments/location_crossover/receiver_comparison/results runs/receiver-comparison
```

## Replay from public measurements

1. Obtain the position and beam-power release at the pinned revision. The optional neural replay also uses the model source from this checkout. [Position-aided prediction study](https://doi.org/10.1109/ICC45041.2023.10278998) · [Upstream code and license notice](https://github.com/jmoraispk/Position-Beam-Prediction/tree/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf#license-and-referencing)

   ```sh
   mkdir -p data
   git clone https://github.com/jmoraispk/Position-Beam-Prediction.git data/position-release
   git -C data/position-release checkout --detach a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf
   ```

2. Save **version 1** of the native Scenario 2 ZIP as `data/scenario2.zip`, preserving its original bytes. It supplies the pass-boundary, coordinate, clock and beam-index audits. [Scenario 2 ZIP](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-02/versions/1)
3. Put the challenge index at `data/native/ml_challenge_dev_radar_pos.csv`. From the native ZIP, copy `scenario34_new/scenario34/scenario34.csv` to `data/native/34/scenario34/scenario34_dev.csv`. Copy the native `unit2/GPS_data/` and `unit1/mmWave_data/` directories beside that manifest, preserving their names. The replay verifies the manifests against the archived digests. The original fit and score receipts document the checked mirror files. The optional GPS mirror downloader uses the Python `requests` package. [DeepSense challenge](https://www.deepsense6g.net/challenge2022/) · [Challenge index mirror](https://www.kaggle.com/datasets/shaimaahassanen/bf-radar) · [Native Scenario 34](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-34) · [Source receipts](experiments/location_crossover/scenario34_results/)

With these inputs in place, run the NumPy replays from the repository root. All three paths may point to existing downloads.

```sh
python -m experiments.location_crossover.reproduce --measurements \
  data/position-release/Gathered_data_DEV data/native data/scenario2.zip
```

To include the raw 32↔33 transfer replay, extract the native manifests and the referenced vehicle GPS and receive-power files under `data/native/32/scenario32` and `data/native/33/scenario33`, alongside the challenge index. Add `--transfer-data data/native` to the command above. [Scenario 32 release](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-32) · [Scenario 33 release](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-33)

This refits the primary encoders, registers and freezes Scenario 34 before scoring, and compares the generated scientific records with the archive. It also runs the eight-recording tracking, radio-selection, guided-pair and exhaustive fixed-pair comparisons, GPS calibration and fix-lag checks, and the few-pass coverage simulation. The same command refits the matched zero-bit challengers on training passes and checks both power conventions from the original 64-beam sweeps. The blind replay generates fresh receipt times and hashes that link them. Commands, pass and sweep outcomes, and the stored interval values must reproduce. The registered protocol is retained at its original path because the freeze authenticates its exact bytes. The freeze records document the local order of operations. They have no independent public timestamp.

To rerun the Scenario 34 payload comparison alone, point the command at the native files listed above. It fits all three maps on the first 23 passes and commits GPS-only commands for 814 eligible targets before scoring the 810 with complete powers. Use a fresh output directory.

```sh
python -m experiments.location_crossover.scenario34_payload.replay --native-data data/native --output runs/scenario34-payload
diff -r experiments/location_crossover/scenario34_payload/results runs/scenario34-payload
```

For the corresponding archive-only check, run `python -m experiments.location_crossover.scenario34_payload.verify`. The cell map scales both coordinates to their training ranges, fits k-means on training GPS and chooses each cell's beam by training coverage. The reported payload is the transmitted cell index. The three map families, seven budgets and two radio comparators share one retrospective band on the eight original test passes.

To refit just the primary seven-recording comparison, use the pinned position release alone.

```sh
python -m experiments.location_crossover.run \
  --data data/position-release/Gathered_data_DEV --output runs/within-recording
diff -r experiments/location_crossover/results runs/within-recording
```

The full-coordinate neural comparison uses a separate CPU environment. Its pinned versions reproduce the archived fits on the reference Linux system.

```sh
python3.11 -m venv runs/neural-env
runs/neural-env/bin/python -m pip install numpy==1.26.4
runs/neural-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.0.1+cpu
runs/neural-env/bin/python -m experiments.location_crossover.full_gps \
  --repo data/position-release --output runs/full-gps
diff -r experiments/location_crossover/full_gps_results runs/full-gps
runs/neural-env/bin/python -m experiments.location_crossover.full_coordinate_s34.replay \
  --repo data/position-release --native-data data/native --output runs/full-coordinate-34
diff -r experiments/location_crossover/full_coordinate_s34/results runs/full-coordinate-34
```

The retrospective Scenario 34 neural reference used the same earlier fixes as the blind two-bit comparison. The network chose 42 different beams and missed 3/810. Fixed radio missed 75/810. The neural-minus-fixed difference was −8.89 pp [−18.13, +0.35], in a nominal simultaneous 95% family with the contrasts against both segment maps. The offline verifier checks the commands and intervals. Adding `--measurements` also verifies all 810 selections against the native powers. [Neural comparisons](experiments/location_crossover/full_coordinate_s34/results/comparison.csv) · [Input and measurement audit](experiments/location_crossover/full_coordinate_s34/independent_check.json)

To repeat the recorded-order sensitivity for Scenarios 3–8, run `python -m experiments.location_crossover.recorded_row_lags.replay --position-data data/position-release/Gathered_data_DEV --output runs/recorded-row-lags`. Each target has five preceding rows in its released group. These arrays lack native times and fix-quality flags. [Paired results for lags 0–5](experiments/location_crossover/recorded_row_lags/results/summary.csv)

The Scenario 2 crossover figure uses the [fixed-pair budget results](experiments/location_crossover/results/risk_by_budget.csv) and [adjusted tracker contrasts](experiments/location_crossover/budget_radio/results/contrasts.csv). To render the loss curves, Scenario 3 action map, forest plot and beam-profile comparison, install Matplotlib 3.11.2 in a plotting environment and run the commands below.

```sh
python -m experiments.location_crossover.loss_distributions.plot --output runs/frozen_policy_loss.pdf
python -m experiments.location_crossover.guided_probes.plot_mapping --output runs/scenario3_pair_map.pdf
python -m experiments.location_crossover.receiver_comparison.plot_forest --output runs/guided_receiver_contrasts.pdf
python -m experiments.location_crossover.recording_selectivity.plot --output runs/beam_profile_effects.pdf
```

## Repository map

| Content | Files |
|---|---|
| Encoder implementations, chronological split and decision rule | [Baselines](baselines/) · [Primary protocol](experiments/location_crossover/protocol.json) · [Fitted maps and results](experiments/location_crossover/results/) |
| Original blind commitment and evaluated sweeps | [Registered protocol](experiments/location_crossover/scenario34_plan.md) · [Registration](experiments/location_crossover/scenario34_results/registration.json) · [Freeze](experiments/location_crossover/scenario34_results/freeze.json) · [814 commands](experiments/location_crossover/scenario34_results/actions.csv) · [810 scored targets](experiments/location_crossover/scenario34_results/score/target_outcomes.csv) |
| Radio tracker, selection folds and fixed GPS budgets | [Tracker settings, per-pass and per-sweep results](experiments/location_crossover/acquisition_tracking/results/) · [Radio selection](experiments/location_crossover/radio_selection/results/) · [Zero through four bits](experiments/location_crossover/budget_radio/results/) |
| Second guided probe and continuous loss | [Frozen pairs and common target IDs](experiments/location_crossover/guided_probes/results/) · [Action-code audit](experiments/location_crossover/guided_probes/recoding_results/) · [Paired intervals and weighting sensitivities](experiments/location_crossover/receiver_comparison/results/) · [Mean and tail losses](experiments/location_crossover/loss_distributions/results/) · [Loss-figure code](experiments/location_crossover/loss_distributions/plot.py) |
| GPS input checks and retrospective subgroups | [Calibration](experiments/location_crossover/calibration_control/results/) · [Scenario 2 fix lag](experiments/location_crossover/recorded_gps_lag/results/) · [Scenario 34 paired earlier fixes](experiments/location_crossover/acquisition_tracking/results/score/lag_summary.json) · [History control](experiments/location_crossover/scenario34_history_holdout/results/reviewer_checks.json) |
| Endpoint selectivity, few-pass coverage and independent-session inventory | [Eight-recording beam profiles](experiments/location_crossover/recording_profiles/results/recordings.csv) · [Profile-stratified comparisons](experiments/location_crossover/recording_selectivity/results/) · [Pass and recording uncertainty](experiments/location_crossover/pass_sensitivity/results/) · [Endpoint and clock checks](experiments/location_crossover/followup_diagnostics/results/) · [Coverage simulation](experiments/location_crossover/scenario34_coverage_review.json) · [GPS-only session audit](experiments/location_crossover/session_feasibility/inventory.json) |

The archive contains derived results and the original freeze records. Obtain raw measurements under the respective providers’ access terms. Please cite the original measurement and position-prediction releases when using the data. [DeepSense dataset paper](https://doi.org/10.1109/MCOM.006.2200730) · [DeepSense citation guidance](https://deepsense6g.net/citations/) · [Position release](https://github.com/jmoraispk/Position-Beam-Prediction)
