"""Fault-injection benchmark: datasets, injectors, instances, sanity tests and labels."""

from amlab.benchmark.datasets import DatasetManifest, load_base, load_manifest
from amlab.benchmark.instance import VARIANTS, build_instance, instance_id, load_hidden

__all__ = [
    "VARIANTS",
    "DatasetManifest",
    "build_instance",
    "instance_id",
    "load_base",
    "load_hidden",
    "load_manifest",
]
