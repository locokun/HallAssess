"""Asset validation without loading neural networks."""
import csv
import hashlib
import json
from pathlib import Path

DOMAINS = ("CCPs", "ER", "F-actin", "Microtubules", "Denoising_Planaria", "Denoising_Tribolium")
BINARY_BACKBONES = {domain: ("convnext_base" if domain in ("ER", "Denoising_Planaria")
                             else "densenet161") for domain in DOMAINS}


def required_checkpoints():
    paths = ["domain_splits_6classes/best_model.pth", "domain_splits_6classes/class_mapping.json",
             "nohallverifier_expert_native/best_of_all_summary.json", "ffa_ca/ffa_ca_bundle.pt",
             "blip-image-captioning-base/pytorch_model.bin", "blip-image-captioning-base/config.json",
             "qwen_model/config.json", "qwen_model/preprocessor_config.json",
             "qwen_model/tokenizer_config.json", "qwen_model/tokenizer.json",
             "qwen_model/model.safetensors.index.json",
             "qwen_model/model-00001-of-00002.safetensors", "qwen_model/model-00002-of-00002.safetensors"]
    for domain in DOMAINS:
        paths += [f"blip_v2_results2/blip_v2_{domain}/best_model.pt",
                  f"nohallverifier_expert_native/{domain}/{domain}_{BINARY_BACKBONES[domain]}_best.pt"]
    return ["checkpoints/" + path for path in paths]


def validate_checkpoints(asset_dir):
    root = Path(asset_dir)
    missing = [path for path in required_checkpoints() if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError("Incomplete full-system checkpoint bundle. Missing:\n" + "\n".join(missing))
    selected = json.loads((root / "checkpoints/nohallverifier_expert_native/best_of_all_summary.json").read_text())
    if any(selected.get(d, {}).get("best_model") != b for d, b in BINARY_BACKBONES.items()):
        raise ValueError("Binary expert selection does not match the released main system.")


def verify_inventory(asset_dir, inventory, full_hash=False):
    root = Path(asset_dir).resolve()
    count = total = 0
    with (root / inventory).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or Path(row["path"]).is_absolute():
                raise ValueError(f"Nonportable inventory path: {row['path']}")
            if not path.is_file() or path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"Missing or wrong-size asset: {row['path']}")
            if full_hash:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {row['path']}")
            count += 1
            total += int(row["bytes"])
    return {"files": count, "bytes": total, "sha256_checked": full_hash}
