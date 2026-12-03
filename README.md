# How many location bits match a second receive-beam probe?

This repository replays public DeepSense 6G roadside measurements to ask whether a short GPS message can save one receive-beam probe and what it adds when the receiver uses both probes. The vehicle and receiver share a fitted location-to-command map. The original radio comparator uses zero location bits, probes the same two training-selected beams on each target, and keeps the stronger measurement. A miss is a power loss **greater than 3 dB** relative to the strongest of 64 beams in that sweep. The receivers are scored on the same eligible targets.

## Findings

| One probe with two GPS bits vs. two fixed radio probes | Test sweeps | Equal-frequency GPS misses | Learned GPS misses | Fixed radio misses |
|---|---:|---:|---:|---:|
| Scenario 2 · same-epoch GPS · 9 released pass groups | 778 | 299 | 323 | 448 |
| Scenario 34 · earlier GPS · 8 passes | 810 | 168 | 162 | 75 |

- **Scenario 2.** One bit first beat fixed radio by observed count (426 and 427 misses). Two bits first met the prespecified rule for both encoders, a simultaneous upper 95% limit at or below zero for GPS minus radio. Both encoders won on all nine held-out passes. Only Scenario 2 retained a match after a retrospective adjustment across seven recordings. It shared a receiver location with a design recording. [Pass counts](experiments/location_crossover/results/pass_misses.csv) · [Adjusted results](experiments/location_crossover/familywise_review.csv)
- **Blind Scenario 34.** The first 23 available passes trained the policies. Earlier GPS determined the commands for the last eight before test RF was opened. Learned GPS incurred 87 excess misses, or +10.74 percentage points. The nominal simultaneous pass-bootstrap interval was [+3.74, +17.75] and the conservative conditional interval was [−98.14, +100]. Only the two-bit road maps were tested blind. [Blind scores and intervals](experiments/location_crossover/scenario34_results/score/results.json)
- **Payload and map design, retrospective.** On the same 810 Scenario 34 sweeps, two bits sent as a fine-map beam index missed 50, a two-dimensional cell label missed 80, and the coverage-optimized road segment missed 162. Fixed RF missed 75 and validation-selected RF missed 63. The menu-index intervals against both included zero. A hindsight set of four beams covered every sweep when the scorer could choose its best member. Compressing the separate neural classifier’s outputs into a four-beam menu gave 38 misses. The six-bit identity code reproduced its three misses. [Fitted maps and oracle floors](experiments/location_crossover/payload_floor/results/) · [Neural-class remaps](experiments/location_crossover/scenario34_class_menu/results/summary.csv)
- **Exact minimum on six cohorts, post hoc.** With one probe, one fixed-length bit can name at most two beams. Probing both covers every sweep the encoder covers. Two bits were the exact minimum for a fixed decoder to beat all 2,016 fixed pairs in Scenarios 2, 5, 6 and 8 with road segments, and also in Scenarios 3 and 34 with the fitted menu index (101 vs. 107 and 50 vs. 59 hindsight-best-pair misses). These are statements about the recorded cohorts. [All-pairs enumeration](experiments/location_crossover/all_pairs_review.csv) · [Encoder counts and floors](experiments/location_crossover/payload_floor/results/results.csv)
- **Guiding the second probe, retrospective.** Across eight equally weighted recordings, moving from validation-selected full-codebook RF to a zero-bit tracker on the location-fitted menu saved 4.96 percentage points for optimized segments. The two-bit guided policy missed 4.40 points fewer than the zero-bit control on the same menu. The GPS-guided tracker beat full-codebook selected RF on all eight recordings and beat the adjacent-index RF tracker on seven. In Scenario 34, adjacent-index RF missed 33/810, zero-bit optimized-menu tracking missed 49, and GPS-guided tracking missed 51. [Paired results and exact pass sign tests](experiments/location_crossover/adjacent_tracker/results/summary.json) · [Menu tracker intervals](experiments/location_crossover/round4_inference/results/menu_pooled.csv)
- **Endpoint and uncertainty, retrospective.** Restricting scoring to the 537 Scenario 34 sweeps with peak-to-training-floor ratio at least 6 dB left 94 optimized-road misses and 21 fixed-pair misses. The two-bit menu index’s raw 50 vs. 63 advantage over validation-selected RF reversed to 32 vs. 20 on those targets. The receiver continued to run on every target. In two empirical eight-pass populations, nominal 95% simultaneous sign-flip envelopes covered both known contrasts in 77.79% and 77.76% of 10,000 studies. Treat the limits as approximate. No fresh Scenario 31 test was run. [Raw, gated and mean-loss comparisons](experiments/location_crossover/snr_endpoint/results/primary_endpoints.csv) · [Calibration](experiments/location_crossover/round4_inference/results/calibration.json) · [Scenario 31 prior-access decision](experiments/location_crossover/revision_audit/gate31.json)

The geographic menu’s crossover against validation-selected RF depends on which recordings contribute. On ungated sweeps, the two-bit menu-minus-radio difference averaged −1.29 percentage points with equal weight across all eight recordings. It was +0.44 after applying the minimum of 100 sweeps and eight passes, which excluded Scenario 6. At the 6 dB gate, the average first crossed zero at three bits both for all eight recordings and for the five meeting that minimum. Scenario 34 itself still had 29 three-bit menu misses versus 20 for radio on 537 gated sweeps. [Pooled contrasts](experiments/location_crossover/payload_floor/results/pooled.csv) · [Recording counts](experiments/location_crossover/payload_floor/results/gates.csv)

**Independent-session replication.** Freeze both road maps at zero through four bits and the training-selected fixed pair before opening evaluation RF. Score the raw 3 dB endpoint on identical GPS-eligible sweeps and report the first budget meeting the simultaneous rule. Separately, the proposed stronger-signal comparison includes three zero-bit alternatives for the GPS-guided tracker: validation-selected full-codebook RF, the selected menu tracker and adjacent-index RF. Register all primary decisions and their familywise error control before scoring new sessions.

## Verify the archive offline

From the checkout root on Linux with Python 3.11, verify the paper’s original and revised archives together. This command needs only NumPy and reads no raw RF.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m experiments.location_crossover.revision_audit.replay
```

The verifier checks SHA-256 receipts, reconstructs the neural-menu commands from the stored classes, checks the 810 scored IDs against the original blind cohort, reconciles headroom and modeled costs, and recalculates the pass intervals and calibration experiments. A discrepancy stops the run. For just the prespecified counts and blind intervals, run `python -m experiments.location_crossover.verify_archive`. [Hashes of the preserved and revised results](experiments/location_crossover/revision_audit/result_sha256.json)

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

To verify the two retrospective reviewer checks, use the position release and Scenario 34 measurements from steps 1 and 3. This command replays the zero-bit tracker at depth three in every recording and scores the two Scenario 34 menu encoders on identical targets. It checks the pass tallies and the pass-29 deletion against the [archived results](experiments/location_crossover/revision_audit/reviewer_checks.json).

```sh
python -m experiments.location_crossover.revision_audit.reviewer_checks \
  --position-data data/position-release/Gathered_data_DEV --native-data data/native
```

To replay the adjacent-index tracker from the raw sweeps, use the same two public inputs. The command checks every two-probe trace against its archive, replays every reset independently, and recomputes the tracker comparisons on common sweep IDs. Use `--archive-only` to recount the comparisons from stored outcomes. [Neighbor rule](experiments/location_crossover/adjacent_tracker/protocol.json) · [Per-sweep commands and outcomes](experiments/location_crossover/adjacent_tracker/results/sweeps.csv)

```sh
python -m experiments.location_crossover.adjacent_tracker.replay \
  --position-data data/position-release/Gathered_data_DEV --native-data data/native
```

For the **full revised-study refit**, prepare the position release, the Scenario 34 files, and the native Scenario 32 and 33 files described below. The reference environment uses NumPy 2.2.6 and SciPy 1.15.3 for coverage optimization. The neural-class arm needs its original CPU environment alongside it.

```sh
python -m pip install -r requirements-revision.txt
python3.11 -m venv .venv-neural
.venv-neural/bin/python -m pip install numpy==1.26.4
.venv-neural/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.0.1+cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.location_crossover.revision_audit.replay \
  --refit data/position-release/Gathered_data_DEV data/native \
  --neural-python .venv-neural/bin/python --figures runs/revised-figures
```

This refits the coverage floors, four payload encoders, zero-bit menu controls and neural-class remaps, scores commands on the common targets, recomputes endpoint and inference results, and compares them with the pinned archives. Pass a new directory to `--figures` to regenerate all seven manuscript figures with the pinned Matplotlib version, including the receiver timeline and the Scenario 34 neural-class payload curve. The native 32/33 inputs support the matched corridor check. Scenario 31 is excluded from RF scoring. The earlier measurement replay commands below also reproduce the original blind registration and temporal grouping checks.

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
| Retrospective payload floors, menu-index encoder and neural-class remaps | [Oracle, folds, predictions and pass totals](experiments/location_crossover/payload_floor/) · [Neural-class menus and actions](experiments/location_crossover/scenario34_class_menu/) |
| Stronger zero-bit tracker, pass signs and simulation | [Menu controls and interval replay](experiments/location_crossover/round4_inference/) |
| Training floors, SNR gates, pricing and geometry | [Pass totals, diagnostics and modeled rates](experiments/location_crossover/snr_endpoint/results/) |
| Encoder implementations, chronological split and decision rule | [Baselines](baselines/) · [Primary protocol](experiments/location_crossover/protocol.json) · [Fitted maps and results](experiments/location_crossover/results/) |
| Original blind commitment and evaluated sweeps | [Registered protocol](experiments/location_crossover/scenario34_plan.md) · [Registration](experiments/location_crossover/scenario34_results/registration.json) · [Freeze](experiments/location_crossover/scenario34_results/freeze.json) · [814 commands](experiments/location_crossover/scenario34_results/actions.csv) · [810 scored targets](experiments/location_crossover/scenario34_results/score/target_outcomes.csv) |
| Radio tracker, selection folds and fixed GPS budgets | [Tracker settings, per-pass and per-sweep results](experiments/location_crossover/acquisition_tracking/results/) · [Radio selection](experiments/location_crossover/radio_selection/results/) · [Zero through four bits](experiments/location_crossover/budget_radio/results/) |
| Second guided probe and continuous loss | [Frozen pairs and common target IDs](experiments/location_crossover/guided_probes/results/) · [Action-code audit](experiments/location_crossover/guided_probes/recoding_results/) · [Paired intervals and weighting sensitivities](experiments/location_crossover/receiver_comparison/results/) · [Mean and tail losses](experiments/location_crossover/loss_distributions/results/) · [Loss-figure code](experiments/location_crossover/loss_distributions/plot.py) |
| GPS input checks and retrospective subgroups | [Calibration](experiments/location_crossover/calibration_control/results/) · [Scenario 2 fix lag](experiments/location_crossover/recorded_gps_lag/results/) · [Scenario 34 paired earlier fixes](experiments/location_crossover/acquisition_tracking/results/score/lag_summary.json) · [History control](experiments/location_crossover/scenario34_history_holdout/results/reviewer_checks.json) |
| Endpoint selectivity, few-pass coverage and independent-session inventory | [Eight-recording beam profiles](experiments/location_crossover/recording_profiles/results/recordings.csv) · [Profile-stratified comparisons](experiments/location_crossover/recording_selectivity/results/) · [Pass and recording uncertainty](experiments/location_crossover/pass_sensitivity/results/) · [Endpoint and clock checks](experiments/location_crossover/followup_diagnostics/results/) · [Coverage simulation](experiments/location_crossover/scenario34_coverage_review.json) · [GPS-only session audit](experiments/location_crossover/session_feasibility/inventory.json) |

The archive contains derived results and the original freeze records. Obtain raw measurements under the respective providers’ access terms. Please cite the original measurement and position-prediction releases when using the data. [DeepSense dataset paper](https://doi.org/10.1109/MCOM.006.2200730) · [DeepSense citation guidance](https://deepsense6g.net/citations/) · [Position release](https://github.com/jmoraispk/Position-Beam-Prediction)
