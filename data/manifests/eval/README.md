# Evaluation manifests

Evaluation datasets are chosen by Workstream D and kept here only as manifests (id, source,
target, metric, fault plan, expected SHA-256). The injector builder keeps the injection
parameters secret from the detector builders until the final evaluation, so manifests for
`eval` are added by the benchmark owner only. Follow the format of `../dev/*.yaml`.

Requirements from the plan: 4 evaluation datasets, two with descriptive and two with neutral
column names; at least one with time structure (for F3) and one with entity structure (F2);
prefer less famous datasets to reduce memorization.
