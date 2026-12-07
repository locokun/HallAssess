"""Explicit image pairs and frozen historical main-experiment inputs."""
from pathlib import Path
from PIL import Image


def asset_path(asset_dir, relative):
    root = Path(asset_dir).expanduser().resolve()
    if Path(relative).is_absolute():
        raise ValueError(f"An asset-relative path is required: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes the asset directory: {relative}")
    return path


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def resolve_second_input(image_path, domain, asset_dir, manifest, *,
                         input_path=None, candidate_size=(224, 224)):
    """Resolve a supplied pair, or reproduce the documented historical lookup.

    A new candidate requires an explicit corresponding input image. Only the
    frozen main cohort can use a historical black placeholder or crop convention.
    """
    if input_path is not None:
        path = Path(input_path).expanduser().resolve()
        return load_rgb(path), {"type": "explicit_pair", "path": str(path)}
    root = Path(asset_dir).expanduser().resolve()
    candidate = Path(image_path).expanduser().resolve()
    relative = str(candidate.relative_to(root)) if candidate.is_relative_to(root) else None
    record = manifest.get(relative, {}).get(domain)
    if record is None:
        raise ValueError("No frozen second input for this image/domain. Supply input_path "
                         "(CLI: --input-image), or an input_path column in the CSV.")
    provenance = dict(record, source="frozen_main_experiment", routed_domain=domain)
    if record["type"] == "legacy_black_placeholder":
        return Image.new("RGB", candidate_size), provenance
    image = load_rgb(asset_path(root, record["path"]))
    if record["type"] == "direct":
        return image, provenance
    if record["type"] == "crop":
        image = image.resize((256, 256), Image.Resampling.BICUBIC)
        patch = int(record["patch_size"])
        x_min = max(0, int(record["x_center"]) - patch // 2)
        y_min = max(0, int(record["y_center"]) - patch // 2)
        # Preserve the original main run's x/y ordering for exact reproducibility.
        return image.crop((y_min, x_min, y_min + patch, x_min + patch)), provenance
    raise ValueError(f"Unknown second-input type: {record['type']}")
