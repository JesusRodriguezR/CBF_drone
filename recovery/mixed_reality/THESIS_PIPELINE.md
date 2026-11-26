# Thesis contribution pipeline — implementation status

The next milestone is repeatable timestamped HIL data and independent perception
evaluation. Keep the existing FSM; do not start the HOCBF before meaningful
perception observations and uncertainty are available. Visual work is justified
only when needed for an experiment (for example explicit wire geometry).

## First implemented increment

```bash
bash recovery/mixed_reality/run_unreal_mr.sh --record-dir /tmp/hil-run-001 --condition nominal
```

The output directory must not already exist. It contains a versioned manifest,
matched composite PNGs, scene/camera requests in `frames.jsonl`, and `timing.csv`.
Timestamps use laptop monotonic seconds with GAP source timestamps mapped by the
existing automatic clock synchronization. The source event remains end-of-readout;
it is not a measured exposure midpoint. Source-to-receive delay therefore is not
an independently verified exposure-to-receive latency.

`experiment_recording.py` defines the initial Observation fields for downstream
perception. `evaluate_observations.py` accepts independent ground-truth and
prediction JSONL files keyed by `(frame_id, object_id)`:

```bash
python3 recovery/mixed_reality/evaluate_observations.py --truth truth.jsonl --predictions predictions.jsonl --output evaluation.json
```

Truth records specify `relative_position_m`, `distance_m`, and optional `eligible`.
Prediction records specify `valid`, relative position/distance, optional 3x3
`covariance_m2`, and optional `distance_variance_m2`. Both must use identical
object identities, reference frame, units, and timestamps. Missing or invalid
predictions count as misses. Reports include detection rate, position/distance
errors, per-observation results, 3D NEES, and scalar Gaussian 95% interval coverage
when the corresponding uncertainty is present. Unmatched predictions are reported,
not automatically labeled false positives without an annotation policy.

## Required before calling the milestone complete

- Log every camera arrival, frame identifier, raw timestamp and clock epoch,
  mocap history, uncertainty bounds, stale/reordering decisions, and render drops.
  Current recording includes completed composites only; its inter-arrival metric
  describes the retained subset and cannot identify full camera loss or throughput.
- Add independently specified wire geometry and ground-truth distances/positions
  to each retained frame. Existing plant bases are not wire ground truth.
- Preserve actual UAV pose and transform provenance in the dataset, not only the
  final Unreal camera transform. Include visibility/evaluation eligibility.
- Add a consumer timeline for observation acceptance and generation timestamp of
  the latest information used. Composite age is not controller/perception AoI.
- Add timing distribution/CDF analysis, effective update rate and full rejection
  accounting. Archive data outside `/tmp` for experiments intended for the thesis.
- Run a real repeatable HIL sequence and validate the dataset. No thesis-quality
  live sequence has been collected by this increment.
- Extend uncertainty evaluation with calibration curves/coverage at multiple
  levels and condition/distance strata before drawing RQ1 conclusions.

Perception, temporal tracking, uncertainty propagation, and the HOCBF are not
implemented by this increment. Missing fields remain null, not fabricated values.
Next: finish complete acquisition/decision logging and explicit wire ground truth;
then select the independent-frame baseline using the screened literature.
