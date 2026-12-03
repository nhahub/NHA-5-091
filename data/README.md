# Data

Only manifests, hashes and schemas are committed. Raw datasets, built instances, lockbox
and oracle files stay out of git (see `.gitignore`).

- `manifests/dev/`: development datasets for pilots and threshold calibration
- `manifests/eval/`: evaluation datasets (added by the benchmark owner)

Build instances outside the repository or under an ignored folder:

    amlab build-instances data/manifests/dev/*.yaml --out benchmark-instances/dev
    amlab sanity --root benchmark-instances/dev

`<root>/platform/<id>/` is what the platform may read. `<root>/hidden/<id>/` holds the
oracle set and the hidden manifest; only benchmark tooling reads it.
