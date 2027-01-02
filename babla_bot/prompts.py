"""Explicit, immutable prompt registry. No runtime hot reload."""
from pathlib import Path
import hashlib

DIRECTORY = Path(__file__).with_name("prompts")
REGISTERED = {
    "spot-v5-experimental": {
        "file": "spot-v5-experimental.txt",
        "sha256": "5680a3bc5a7fac4f799b6f15a819c5b620761f6a61b180a94ebc6a85ed1f48fa",
        "approved": True,
    },
    "spot-v4-flex": {
        "file": "spot-v4-flex.txt",
        "sha256": "091131ea1e17126299d83cdc7a05a220300088a4786a58e3fde9746deb86a22b",
        "approved": True,
    },
    "spot-v3-hybrid": {
        "file": "spot-v3-hybrid.txt",
        "sha256": "45052e9d26e135140e3f1ad66d6b3ccd1b6141b4223e32e08afda8f85ee014f6",
        "approved": True,
    },
    "spot-v2-multi": {
        "file": "spot-v2-multi.txt",
        "sha256": "38b5a511d9de93ad9422702b5ce58dfbbaf9592e31c728f694d40035321c8e12",
        "approved": True,
    },
    "spot-v1": {
        "file": "spot-v1.txt",
        "sha256": "f640a54d9fd7578c145216cc63f791342d712d0f5cc8c7cea21f46ebf3312b2f",
        "approved": True,
    },
}
CANDIDATE_FILES = {"spot-v2": "spot-v2.candidate.txt"}


def load_prompt(version):
    spec = REGISTERED.get(version)
    if spec is None or spec.get("approved") is not True:
        raise ValueError("Незарегистрированная версия промпта: " + str(version))
    data = (DIRECTORY / spec["file"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("Хеш промпта не совпадает с зарегистрированным")
    return data.decode("utf-8")


def prompt_sha256(version):
    return hashlib.sha256(load_prompt(version).encode("utf-8")).hexdigest()
