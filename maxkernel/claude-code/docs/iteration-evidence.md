# Per-iteration evidence

New runs through `deploy/skypilot/local_agent.py` enable this protocol. Previously prepared runs retain their original protocol. The planner writes one `iter<N>/roofline.json`. For example, a hypothetical read-only workload with 4 MiB of compulsory traffic could use:

```json
{
  "hypothesis": "Coarsening query ownership reduces repeated KV reads",
  "control": "single-partition incumbent on the same workload",
  "prediction": "The model predicts one fewer KV pass. Test the change in complete device time and seek aligned read counts.",
  "next_action": "Compare two query tiles while holding KV tile and buffering fixed",
  "cases": [{
    "workload": "example shape and dtype",
    "traffic_assumptions": "4 MiB compulsory, modeled two full passes",
    "hardware_source": "substitute measured hardware or cited device specification",
    "flops": 1000000, "minimum_bytes": 4194304, "estimated_bytes": 8388608,
    "peak_flops_s": null, "bandwidth_bytes_s": null
  }]
}
```

Use null for unknown quantities. Record the actual shape, precision, tile, partition count, buffering and workload for each case. From iteration 2, include `previous_decision_sha256` from the preceding iteration's `decision.json`. Each hardware evaluation saves its recalculated model alongside its source and harness snapshot. A new tile or partition layout requires a revised traffic estimate.

After evaluating the final candidate, write `verdict.json` in the iteration directory. Supply `evaluation` as the relative `hardware_evaluations/<version>` directory, `verdict` as `supported`, `refuted` or `inconclusive`, and text fields `evidence` and `next_action`. Cite the candidate, measurement and observation that tested the prediction. Use null evaluation and an inconclusive verdict when an iteration fails before hardware evaluation. The worker closes the decision with `tools/iteration_evidence.py <iteration-directory>`. Candidate ranking uses the complete uninstrumented device measurement.

For a scheduling A/B, keep shapes and tiles fixed, add `jax.named_scope` around existing loops or stages in a diagnostic copy and reuse scopes emitted by `emit_pipeline`. Generate a profile-only script using `deploy/skypilot/diagnostic_profile.py --help` and dispatch it with the normal `tpu_client.py --action profile` into its own output directory. Check the trace for expected scopes and the matched loop body. Differences in issue order should reproduce across captures before attributing a timing change. Trace-derived instruction timestamps can include interpolation.

For framework comparisons use the same kernel sources, model, workload, resource budget and iteration count. Track full-module median, correctness rate, candidate attempts, TPU time and model use across independent runs. Compare the e613594 baseline with each enabled diagnostic or structural change and include diagnostic jobs in its cost.

Inspect raw device counter series by running `python tools/analyze_trace.py --counter 'MXU.*BUSY|HBM.*READ|DMA.*QUEUE' <trace.xplane.pb>`. Samples retain exporter values, descriptions, units when supplied, and trace-viewer timestamps. The default report records the number of available series. Single cumulative readings do not establish kernel utilization. Custom call tracing requires a compatible JAX/libtpu build, for example JAX 0.11 and libtpu 0.0.44 or later.

Run `python tools/compare_device_runs.py <control-run> <trial-run>` after paired final evaluations. It checks workload identity, validation scope, hardware/software and iteration budget, then reports both raw medians, original-library speedups, and the number of hardware requests. Record model configuration, resource budgets and any queue time separately for each replicate.
