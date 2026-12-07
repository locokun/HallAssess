"""Frozen main-system inference: domain, experts, FFA+CA and Qwen arbiter."""
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from transformers import AutoProcessor, BlipModel, Qwen2VLForConditionalGeneration
from langgraph.graph import StateGraph, START, END
from .vision_util import process_vision_info


HALLUCINATION_CLASSES = {
    0: "Artifacts",
    1: "Generated textures",
    2: "Missing textures",
    3: "NoHall",
    4: "Distortions",
}


FRIENDLY_TO_INTERNAL_DATASET = {
    "CCPs": "CCPs",
    "ER": "ER",
    "F-actin": "F-actin",
    "Microtubules": "Microtubules",
    "Planaria": "Denoising_Planaria",
    "Tribolium": "Denoising_Tribolium",
}


INTERNAL_TO_FRIENDLY_DATASET = {v: k for k, v in FRIENDLY_TO_INTERNAL_DATASET.items()}


DOMAIN_FOLDER_TO_FRIENDLY = {
    "task1_CCPs_Patch32": "CCPs",
    "task1_ER_Patch32": "ER",
    "task1_F-actin_Patch32": "F-actin",
    "task1_Microtubules_Patch32": "Microtubules",
    "task2_Denoising_Planaria_Patch64": "Planaria",
    "task2_Denoising_Tribolium_Patch64": "Tribolium",
}


class PatchGraphState(TypedDict, total=False):
    image_path: str
    input_path: Optional[str]
    domain_result: Dict[str, Any]
    hallucination_result: Dict[str, Any]
    nohall_result: Dict[str, Any]
    ffa_ca_result: Dict[str, Any]
    arbiter_result: Dict[str, Any]
    error: Optional[str]


def load_rgb_image(image_path: str, fallback_size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """Actual candidate files must exist; no silent replacement of corrupt images."""
    with Image.open(image_path) as image:
        return image.convert("RGB")


def tensor_probs_to_dict(probs: torch.Tensor, names: List[str]) -> Dict[str, float]:
    values = probs.detach().float().cpu().tolist()
    return {name: float(v) for name, v in zip(names, values)}


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_\-]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def ensure_exists(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def canonical_internal_dataset(dataset_name: str) -> str:
    if dataset_name in FRIENDLY_TO_INTERNAL_DATASET:
        return FRIENDLY_TO_INTERNAL_DATASET[dataset_name]
    return dataset_name


def friendly_dataset_name(dataset_name: str) -> str:
    if dataset_name in INTERNAL_TO_FRIENDLY_DATASET:
        return INTERNAL_TO_FRIENDLY_DATASET[dataset_name]
    if dataset_name in DOMAIN_FOLDER_TO_FRIENDLY:
        return DOMAIN_FOLDER_TO_FRIENDLY[dataset_name]
    return dataset_name


def argmax_without_index(values: List[float], excluded_idx: int) -> int:
    best_idx = None
    best_val = -math.inf
    for idx, val in enumerate(values):
        if idx == excluded_idx:
            continue
        if val > best_val:
            best_idx = idx
            best_val = val
    return 0 if best_idx is None else best_idx


class DomainDatasetModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_state_dict_flexibly(model: nn.Module, state_dict: Dict[str, Any], prefixes: Optional[List[str]] = None) -> None:
    prefixes = prefixes or []
    tried_state_dicts = [state_dict]
    for prefix in prefixes:
        stripped = {}
        has_prefix = False
        for key, value in state_dict.items():
            if key.startswith(prefix):
                stripped[key[len(prefix):]] = value
                has_prefix = True
            else:
                stripped[key] = value
        if has_prefix:
            tried_state_dicts.append(stripped)

    last_error = None
    for candidate in tried_state_dicts:
        try:
            model.load_state_dict(candidate)
            return
        except RuntimeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error


class BlipDualClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.backbone = BlipModel.from_pretrained(model_name)
        self.vision_model = self.backbone.vision_model
        self.hidden_size = self.backbone.config.vision_config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, num_classes),
        )

    def forward(self, pixel_values_gt: torch.Tensor, pixel_values_lr: torch.Tensor) -> torch.Tensor:
        out_gt = self.vision_model(pixel_values=pixel_values_gt).pooler_output
        out_lr = self.vision_model(pixel_values=pixel_values_lr).pooler_output
        fused = torch.cat([out_gt, out_lr], dim=1)
        return self.classifier(fused)


class BlipSingleClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 2):
        super().__init__()
        self.backbone = BlipModel.from_pretrained(model_name)
        self.vision_model = self.backbone.vision_model
        self.hidden_size = self.backbone.config.vision_config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(self.hidden_size // 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_model(pixel_values=pixel_values).pooler_output
        return self.classifier(out)


class DomainVerifierAgent:
    def __init__(self, domain_dir: Path, device: str):
        self.domain_dir = Path(domain_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ensure_exists(self.domain_dir / "best_model.pth", "domain verifier checkpoint")
        ensure_exists(self.domain_dir / "class_mapping.json", "domain verifier class mapping")

        with open(self.domain_dir / "class_mapping.json", "r") as f:
            raw_mapping = json.load(f)

        self.id_to_folder = {int(v): k for k, v in raw_mapping.items()}
        self.id_to_friendly = {
            idx: friendly_dataset_name(folder_name) for idx, folder_name in self.id_to_folder.items()
        }
        self.class_names = [self.id_to_friendly[idx] for idx in sorted(self.id_to_friendly)]

        self.model = DomainDatasetModel(num_classes=len(self.id_to_folder))
        state_dict = torch.load(self.domain_dir / "best_model.pth", map_location=self.device)
        if any(key.startswith("model.") for key in state_dict.keys()):
            load_state_dict_flexibly(self.model, state_dict, prefixes=["model."])
        else:
            self.model.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def predict(self, image_path: str) -> Dict[str, Any]:
        image = load_rgb_image(image_path)
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)[0]
        probs = torch.softmax(logits, dim=0)
        pred_id = int(torch.argmax(probs).item())
        pred_dataset = self.id_to_friendly[pred_id]
        return {
            "pred_dataset": pred_dataset,
            "pred_dataset_id": pred_id,
            "pred_dataset_key": canonical_internal_dataset(pred_dataset),
            "probs": tensor_probs_to_dict(probs, [self.id_to_friendly[i] for i in sorted(self.id_to_friendly)]),
        }


class HallucinationExpertAgent:
    def __init__(
        self,
        model_root: Path,
        datahallpatch_root: Path,
        lr_root: Path,
        blip_backbone_path: str,
        device: str,
    ):
        self.model_root = Path(model_root)
        self.datahallpatch_root = Path(datahallpatch_root)
        self.lr_root = Path(lr_root)
        self.blip_backbone_path = blip_backbone_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_cache: Dict[str, BlipDualClassifier] = {}
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def get_model_path(self, dataset_name: str) -> Path:
        dataset_key = canonical_internal_dataset(dataset_name)
        path = self.model_root / f"blip_v2_{dataset_key}" / "best_model.pt"
        ensure_exists(path, f"hallucination expert checkpoint for dataset {dataset_name}")
        return path

    def get_model(self, dataset_name: str) -> BlipDualClassifier:
        dataset_key = canonical_internal_dataset(dataset_name)
        if dataset_key not in self.model_cache:
            ckpt = self.get_model_path(dataset_key)
            model = BlipDualClassifier(self.blip_backbone_path, num_classes=5)
            state_dict = torch.load(ckpt, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.model_cache[dataset_key] = model
        return self.model_cache[dataset_key]

    def build_inputs(self, image_path: str, dataset_name: str, input_path: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        from .inputs import resolve_second_input
        candidate = load_rgb_image(image_path)
        second, provenance = resolve_second_input(
            image_path, canonical_internal_dataset(dataset_name), self.asset_dir,
            self.reference_manifest, input_path=input_path, candidate_size=candidate.size,
        )
        self.last_second_input = provenance
        candidate_tensor = self.transform(candidate).unsqueeze(0).to(self.device)
        input_tensor = self.transform(second).unsqueeze(0).to(self.device)
        return candidate_tensor, input_tensor

    @torch.no_grad()
    def predict(self, image_path: str, dataset_name: str, input_path: Optional[str] = None) -> Dict[str, Any]:
        model = self.get_model(dataset_name)
        gt_tensor, lr_tensor = self.build_inputs(image_path, dataset_name, input_path=input_path)
        logits = model(gt_tensor, lr_tensor)[0]
        probs = torch.softmax(logits, dim=0)
        pred_class = int(torch.argmax(probs).item())
        pred_name = HALLUCINATION_CLASSES[pred_class]
        return {
            "pred_class": pred_class,
            "pred_class_name": pred_name,
            "probs": tensor_probs_to_dict(probs, [HALLUCINATION_CLASSES[i] for i in range(5)]),
            "short_text": f"The hallucination classifier predicts {pred_name} with highest confidence.",
            "second_input": self.last_second_input,
        }


class NoHallVerifierAgent:
    def __init__(self, model_root: Path, blip_backbone_path: str, device: str):
        self.model_root = Path(model_root)
        self.blip_backbone_path = blip_backbone_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_cache: Dict[str, nn.Module] = {}
        summary_path = self.model_root / "best_of_all_summary.json"
        ensure_exists(summary_path, "nohall verifier summary")
        with open(summary_path, "r") as f:
            self.summary = json.load(f)

    def get_best_backbone(self, dataset_name: str) -> str:
        dataset_key = canonical_internal_dataset(dataset_name)
        info = self.summary.get(dataset_key)
        if info is None:
            raise FileNotFoundError(
                f"Missing nohall summary entry for dataset {dataset_name} in {self.model_root / 'best_of_all_summary.json'}"
            )
        backbone = info.get("best_model")
        if backbone is None:
            raise FileNotFoundError(f"Missing best_model for dataset {dataset_name} in nohall summary")
        return backbone

    def get_model_path(self, dataset_name: str, backbone: str) -> Path:
        dataset_key = canonical_internal_dataset(dataset_name)
        path = self.model_root / dataset_key / f"{dataset_key}_{backbone}_best.pt"
        ensure_exists(path, f"nohall verifier checkpoint for dataset {dataset_name} backbone {backbone}")
        return path

    def build_model(self, backbone: str) -> Tuple[nn.Module, bool]:
        if backbone == "densenet161":
            model = models.densenet161(weights=None)
            model.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(model.classifier.in_features, 2),
            )
            return model, False
        if backbone == "convnext_base":
            model = models.convnext_base(weights=None)
            model.classifier[2] = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(model.classifier[2].in_features, 2),
            )
            return model, False
        if backbone == "swin_t":
            model = models.swin_t(weights=None)
            model.head = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(model.head.in_features, 2),
            )
            return model, True
        if backbone == "blip":
            return BlipSingleClassifier(self.blip_backbone_path, num_classes=2), True
        raise ValueError(f"Unsupported nohall backbone: {backbone}")

    def get_transform(self, backbone: str):
        if backbone in {"blip", "swin_t"}:
            return transforms.Compose([
                transforms.Resize((224, 224), interpolation=Image.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711],
                ),
            ])
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def get_model(self, dataset_name: str) -> Tuple[nn.Module, str]:
        dataset_key = canonical_internal_dataset(dataset_name)
        backbone = self.get_best_backbone(dataset_key)
        cache_key = f"{dataset_key}:{backbone}"
        if cache_key not in self.model_cache:
            path = self.get_model_path(dataset_key, backbone)
            model, _ = self.build_model(backbone)
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.model_cache[cache_key] = model
        return self.model_cache[cache_key], backbone

    @torch.no_grad()
    def predict(self, image_path: str, dataset_name: str) -> Dict[str, Any]:
        model, backbone = self.get_model(dataset_name)
        transform = self.get_transform(backbone)
        image = load_rgb_image(image_path, fallback_size=(256, 256))
        x = transform(image).unsqueeze(0).to(self.device)
        logits = model(x)[0]
        probs = torch.softmax(logits, dim=0)
        nohall_prob = float(probs[1].item())
        hall_prob = float(probs[0].item())
        pred_binary = "NoHall" if nohall_prob >= hall_prob else "Hallucination"
        short_text = (
            "The no-hallucination verifier is confident that this patch is clean."
            if pred_binary == "NoHall"
            else "The no-hallucination verifier is confident that this patch contains hallucination."
        )
        return {
            "pred_binary": pred_binary,
            "backbone": backbone,
            "probs": {
                "NoHall": nohall_prob,
                "Hallucination": hall_prob,
            },
            "short_text": short_text,
        }


class FFACAAgent:
    def __init__(self, bundle_path: str, device: str = "cuda:0"):
        self.bundle_path = Path(bundle_path)
        ensure_exists(self.bundle_path, "FFA+CA bundle checkpoint")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.bundle = torch.load(self.bundle_path, map_location=self.device)
        self.feature_dim = int(self.bundle.get("feature_dim", 128))
        self.domain_order = list(self.bundle.get("domain_order", ["CCPs", "ER", "F-actin", "Microtubules", "Planaria", "Tribolium"]))

        backbone = models.resnet18(weights=None)
        in_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.ffa_backbone = backbone
        self.ffa_projector = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, self.feature_dim),
        )

        self.ca_input_dim = int(self.bundle.get("ca_input_dim", self.feature_dim + 5 + 2 + len(self.domain_order)))
        self.ca_head = nn.Sequential(
            nn.Linear(self.ca_input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 5),
        )

        self._load_states()
        self.ffa_backbone.to(self.device).eval()
        self.ffa_projector.to(self.device).eval()
        self.ca_head.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _load_states(self) -> None:
        ffa_state = self.bundle.get("ffa_state_dict", {})
        ca_state = self.bundle.get("ca_state_dict", {})

        backbone_state = {k.replace("backbone.", "", 1): v for k, v in ffa_state.items() if k.startswith("backbone.")}
        projector_state = {k.replace("projector.", "", 1): v for k, v in ffa_state.items() if k.startswith("projector.")}

        self.ffa_backbone.load_state_dict(backbone_state, strict=True)
        self.ffa_projector.load_state_dict(projector_state, strict=True)
        ca_clean_state = {
            (k.replace("net.", "", 1) if k.startswith("net.") else k): v
            for k, v in ca_state.items()
        }
        self.ca_head.load_state_dict(ca_clean_state, strict=True)

    @torch.no_grad()
    def predict(
        self,
        image_path: str,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        image = load_rgb_image(image_path, fallback_size=(256, 256))
        x = self.transform(image).unsqueeze(0).to(self.device)

        feats = self.ffa_backbone(x)
        emb = self.ffa_projector(feats)

        hall_vec = [float(hallucination_result["probs"][HALLUCINATION_CLASSES[i]]) for i in range(5)]
        nohall_vec = [
            float(nohall_result["probs"]["Hallucination"]),
            float(nohall_result["probs"]["NoHall"]),
        ]
        domain_vec = [float(domain_result["probs"].get(k, 0.0)) for k in self.domain_order]

        inp = torch.cat(
            [
                emb,
                torch.tensor([hall_vec], dtype=torch.float32, device=self.device),
                torch.tensor([nohall_vec], dtype=torch.float32, device=self.device),
                torch.tensor([domain_vec], dtype=torch.float32, device=self.device),
            ],
            dim=1,
        )

        logits = self.ca_head(inp)[0]
        probs = torch.softmax(logits, dim=0)
        pred = int(torch.argmax(probs).item())
        conf = float(torch.max(probs).item())
        return {
            "pred_class": pred,
            "pred_class_name": HALLUCINATION_CLASSES[pred],
            "confidence": conf,
            "probs": {HALLUCINATION_CLASSES[i]: float(probs[i].item()) for i in range(5)},
        }


class ArbiterAgent:
    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        max_new_tokens: int = 256,
        mode: str = "hybrid",
    ):
        self.model_path = model_path
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self.mode = mode
        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()

    def should_allow_llm_override(
        self,
        requested_class: int,
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        rule_prior: Dict[str, Any],
    ) -> Tuple[bool, str]:
        rule_class = int(rule_prior["final_class"])
        if requested_class == rule_class:
            return True, "LLM agrees with the rule prior."

        nohall_prob = float(nohall_result["probs"]["NoHall"])
        hall_binary_prob = float(nohall_result["probs"]["Hallucination"])
        hall_probs = hallucination_result["probs"]
        hall_margin = float(rule_prior["hall_margin"])
        boundary_gap = abs(nohall_prob - hall_binary_prob)
        top_non_nohall = int(rule_prior["top_non_nohall_class"])
        hall_pred = int(hallucination_result["pred_class"])

        if rule_prior["conflict_type"].startswith("strong_") or rule_prior["conflict_type"] == "moderate_nohall_recovery":
            return False, "Rule prior is protected by a strong conflict or NoHall recovery rule."

        if rule_prior["strong_agreement"]:
            return False, "Rule prior is protected by strong expert agreement."

        if boundary_gap > 0.20 and requested_class == 3:
            return False, "NoHall override rejected because the binary boundary is not ambiguous enough."

        if boundary_gap > 0.20 and requested_class != 3 and nohall_prob >= 0.80:
            return False, "Hallucination override rejected because the no-hall verifier strongly prefers NoHall."

        if requested_class == 3:
            if nohall_prob < 0.60 and float(hall_probs["NoHall"]) < 0.25:
                return False, "NoHall override rejected because both experts provide insufficient NoHall support."
            return True, "NoHall override allowed in an ambiguous boundary region."

        if requested_class not in {hall_pred, top_non_nohall}:
            return False, "Hallucination override rejected because the requested subtype is unsupported by the 5-class expert."

        if hall_binary_prob < 0.60:
            return False, "Hallucination override rejected because the no-hall verifier does not strongly reject NoHall."

        if hall_margin > 0.18 and requested_class != hall_pred:
            return False, "Hallucination override rejected because the 5-class expert already has a clear winning subtype."

        return True, "Hallucination override allowed in an uncertain region with expert support."

    def compute_rule_prior(
        self,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        ffa_ca_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hall_probs_dict = hallucination_result["probs"]
        hall_probs = [float(hall_probs_dict[HALLUCINATION_CLASSES[idx]]) for idx in range(5)]
        hall_pred = int(hallucination_result["pred_class"])
        nohall_prob = float(nohall_result["probs"]["NoHall"])
        hall_binary_prob = float(nohall_result["probs"]["Hallucination"])
        domain_conf = max(float(v) for v in domain_result["probs"].values())

        sorted_hall = sorted(enumerate(hall_probs), key=lambda x: x[1], reverse=True)
        top1_idx, top1_prob = sorted_hall[0]
        top2_idx, top2_prob = sorted_hall[1]
        hall_margin = top1_prob - top2_prob

        top_non_nohall_idx = argmax_without_index(hall_probs, excluded_idx=3)

        if nohall_prob >= 0.80:
            simple_pred = 3
        elif hall_pred != 3:
            simple_pred = hall_pred
        elif hall_binary_prob > nohall_prob:
            simple_pred = top_non_nohall_idx
        else:
            simple_pred = 3

        combined_scores = []
        for class_id in range(5):
            base_prob = hall_probs[class_id]
            if class_id == 3:
                score = base_prob * (0.20 + 1.80 * nohall_prob)
            else:
                score = base_prob * (0.20 + 1.80 * hall_binary_prob)
            combined_scores.append(score)

        combined_pred = int(simple_pred)
        conflict_type = "none"
        if hall_pred != 3 and nohall_prob >= 0.95 and top1_idx == hall_pred and top1_prob >= 0.62 and hall_margin >= 0.25:
            conflict_type = "strong_subtype_recovery"
            combined_pred = hall_pred
        elif hall_pred == 3 and hall_binary_prob >= 0.95:
            conflict_type = "strong_hall_conflict"
            combined_pred = top_non_nohall_idx
        elif hall_pred != 3 and nohall_prob >= 0.95:
            conflict_type = "strong_nohall_conflict"
            combined_pred = 3
        elif hall_pred != 3 and nohall_prob >= 0.72 and hall_probs[3] >= 0.20:
            conflict_type = "moderate_nohall_recovery"
            combined_pred = 3
        elif hall_pred == 3 and hall_binary_prob > nohall_prob:
            conflict_type = "moderate_hall_conflict"
            combined_pred = top_non_nohall_idx
        elif hall_pred != 3 and nohall_prob >= 0.80:
            conflict_type = "moderate_nohall_conflict"
            combined_pred = 3

        agreement = (
            (hall_pred == 3 and nohall_prob >= hall_binary_prob)
            or (hall_pred != 3 and hall_binary_prob > nohall_prob)
        )
        strong_agreement = agreement and max(nohall_prob, hall_binary_prob) >= 0.97 and hall_margin >= 0.20
        ca_applied = False
        ca_confidence = None

        if ffa_ca_result is not None:
            ca_pred = int(ffa_ca_result.get("pred_class", combined_pred))
            ca_confidence = float(ffa_ca_result.get("confidence", 0.0))
            if not strong_agreement and conflict_type not in {"strong_hall_conflict", "strong_nohall_conflict"}:
                if conflict_type == "moderate_hall_conflict" and ca_pred != 3 and ca_confidence >= 0.80:
                    combined_pred = ca_pred
                    conflict_type = "ca_moderate_hall_recovery"
                    ca_applied = True
                elif (
                    ca_pred == 3
                    and ca_confidence >= 0.45
                    and 0.60 <= nohall_prob < 0.80
                    and hall_pred != 3
                    and top1_prob < 0.90
                ):
                    combined_pred = 3
                    conflict_type = "ca_ambiguous_nohall_recovery"
                    ca_applied = True
                elif combined_pred == 3 and ca_pred != 3 and ca_confidence >= 0.80 and ca_pred == hall_pred and hall_probs[ca_pred] >= 0.55 and hall_margin >= 0.12:
                    combined_pred = ca_pred
                    conflict_type = "ca_subtype_recovery"
                    ca_applied = True
                elif combined_pred != 3 and ca_pred == 3 and nohall_prob >= 0.78 and hall_probs[3] >= 0.30:
                    combined_pred = 3
                    conflict_type = "ca_nohall_recovery"
                    ca_applied = True

        should_skip_llm = (
            conflict_type.startswith("strong_")
            or conflict_type in {
                "moderate_nohall_recovery",
                "ca_subtype_recovery",
                "ca_nohall_recovery",
                "ca_moderate_hall_recovery",
                "ca_ambiguous_nohall_recovery",
            }
            or strong_agreement
        )

        if conflict_type == "strong_subtype_recovery":
            rationale = (
                f"Strong subtype recovery: the no-hallucination verifier strongly supports NoHall ({nohall_prob:.3f}), but the 5-class expert has an unusually strong "
                f"and well-separated hallucination subtype prediction for {HALLUCINATION_CLASSES[combined_pred]} "
                f"(prob={top1_prob:.3f}, margin={hall_margin:.3f}). Keep the hallucination subtype as the safer default and only allow the LLM to overturn it with very strong visual evidence."
            )
        elif conflict_type == "strong_hall_conflict":
            rationale = (
                f"Strong conflict: the 5-class expert predicts NoHall, but the no-hallucination verifier strongly rejects NoHall "
                f"(Hallucination={hall_binary_prob:.3f}). Prefer the strongest non-NoHall class {HALLUCINATION_CLASSES[combined_pred]}."
            )
        elif conflict_type == "strong_nohall_conflict":
            rationale = (
                f"Strong conflict: the 5-class expert predicts a hallucination class, but the no-hallucination verifier strongly supports NoHall "
                f"(NoHall={nohall_prob:.3f}). Prefer NoHall."
            )
        elif conflict_type == "moderate_nohall_recovery":
            rationale = (
                f"Recovery rule: the simple fusion baseline still predicts a hallucination class, but the no-hallucination verifier gives a moderately high "
                f"NoHall score ({nohall_prob:.3f}) and the 5-class expert also leaves meaningful probability mass on NoHall ({hall_probs[3]:.3f}). "
                f"Promote the final decision to NoHall."
            )
        elif strong_agreement:
            rationale = (
                f"Strong agreement between experts with high confidence. Use {HALLUCINATION_CLASSES[combined_pred]} directly."
            )
        elif conflict_type == "ca_subtype_recovery":
            rationale = (
                f"CA recovery: FFA+CA strongly supports hallucination subtype {HALLUCINATION_CLASSES[combined_pred]} "
                f"(confidence={ca_confidence:.3f}) and agrees with the 5-class expert, so override the NoHall-leaning fusion output."
            )
        elif conflict_type == "ca_nohall_recovery":
            rationale = (
                f"CA recovery: FFA+CA strongly supports NoHall (confidence={ca_confidence:.3f}) under a noisy subtype conflict. "
                f"Keep NoHall as the safer decision."
            )
        elif conflict_type == "ca_moderate_hall_recovery":
            rationale = (
                f"CA recovery: in a moderate Hall-versus-NoHall conflict, FFA+CA strongly supports subtype "
                f"{HALLUCINATION_CLASSES[combined_pred]} (confidence={ca_confidence:.3f}), so prefer that subtype."
            )
        elif conflict_type == "ca_ambiguous_nohall_recovery":
            rationale = (
                f"CA recovery: in an ambiguous NoHall boundary region, FFA+CA votes NoHall with confidence={ca_confidence:.3f}. "
                f"Promote decision to NoHall to reduce false hallucination alarms."
            )
        else:
            rationale = (
                f"Start from the simple-fusion baseline and only deviate when the conflict rules indicate a safer alternative. "
                f"Current prior label is {HALLUCINATION_CLASSES[combined_pred]}."
            )

        return {
            "final_class": combined_pred,
            "final_class_name": HALLUCINATION_CLASSES[combined_pred],
            "conflict_type": conflict_type,
            "hall_margin": float(hall_margin),
            "domain_confidence": float(domain_conf),
            "strong_agreement": bool(strong_agreement),
            "should_skip_llm": bool(should_skip_llm),
            "ca_applied": bool(ca_applied),
            "ca_confidence": float(ca_confidence) if ca_confidence is not None else None,
            "top_non_nohall_class": int(top_non_nohall_idx),
            "top_non_nohall_class_name": HALLUCINATION_CLASSES[top_non_nohall_idx],
            "combined_scores": {
                HALLUCINATION_CLASSES[idx]: float(score) for idx, score in enumerate(combined_scores)
            },
            "rationale": rationale,
        }

    def build_rule_only_result(
        self,
        rule_prior: Dict[str, Any],
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        explanation = (
            f"Rule-prior arbiter decision: the patch is assigned to {rule_prior['final_class_name']}. "
            f"Domain verifier favors {domain_result['pred_dataset']}. "
            f"5-class expert predicts {hallucination_result['pred_class_name']}. "
            f"No-hallucination verifier predicts {nohall_result['pred_binary']}. "
            f"{rule_prior['rationale']}"
        )
        return {
            "final_class": int(rule_prior["final_class"]),
            "final_class_name": rule_prior["final_class_name"],
            "explanation": explanation,
            "raw_text": "<rule_prior_only>",
            "parse_failed": False,
            "arbiter_mode": "rule_only",
            "rule_prior": rule_prior,
        }

    def apply_consistency_rules(
        self,
        parsed: Dict[str, Any],
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        rule_prior: Dict[str, Any],
    ) -> Dict[str, Any]:
        final_class = int(parsed["final_class"])
        nohall_prob = float(nohall_result["probs"]["NoHall"])
        hall_binary_prob = float(nohall_result["probs"]["Hallucination"])

        override_reason = None
        if nohall_prob >= 0.995 and final_class != 3:
            override_reason = "Consistency override: near-certain NoHall score from the no-hallucination verifier."
        elif hall_binary_prob >= 0.995 and final_class == 3:
            override_reason = "Consistency override: near-certain hallucination score from the no-hallucination verifier."

        if override_reason is not None:
            result = self.fallback_result(
                parsed.get("raw_text", ""),
                domain_result,
                hallucination_result,
                nohall_result,
                rule_prior=rule_prior,
            )
            result["parse_failed"] = False
            result["arbiter_mode"] = "hybrid_llm_overridden"
            result["raw_text"] = parsed.get("raw_text", "")
            result["explanation"] = f"{override_reason} {result['explanation']}"
            result["rule_prior"] = rule_prior
            return result

        allow_override, override_note = self.should_allow_llm_override(
            requested_class=final_class,
            hallucination_result=hallucination_result,
            nohall_result=nohall_result,
            rule_prior=rule_prior,
        )

        if allow_override:
            parsed["arbiter_mode"] = "hybrid_rule_led_llm_checked"
            parsed["rule_prior"] = rule_prior
            parsed["explanation"] = f"{override_note} {parsed['explanation']}"
            return parsed

        result = self.build_rule_only_result(rule_prior, domain_result, hallucination_result, nohall_result)
        result["raw_text"] = parsed.get("raw_text", "")
        result["parse_failed"] = False
        result["arbiter_mode"] = "hybrid_rule_led_llm_constrained"
        result["explanation"] = f"{override_note} {result['explanation']}"
        result["rule_prior"] = rule_prior
        return result

    def build_prompt(
        self,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        rule_prior: Dict[str, Any],
    ) -> str:
        return f"""
You are the final arbiter for microscopy patch hallucination classification.
    Your decision must be rule-guided with LLM verification: inspect the patch image, verify whether the rule_prior looks justified, and only propose an override when the image and both experts indicate that the rule prior is likely unsafe.
Return only one valid JSON object.

Label mapping:
0 = Artifacts
1 = Generated textures
2 = Missing textures
3 = NoHall
4 = Distortions

Rules:
1. First decide whether the image visually looks clean or hallucinated.
2. Use the no-hallucination verifier mainly for the NoHall versus hallucination boundary.
3. Use the 5-class expert mainly for hallucination subtype selection after you decide the patch is hallucinated.
4. Use the domain verifier only as dataset context, not as the final authority.
5. Treat the rule_prior as the default answer. Only disagree when the visual evidence is clear and the expert evidence also supports the override.
6. Never override a strong NoHall or strong hallucination boundary using weak visual intuition.
7. If the visual evidence is weak, keep the rule_prior and explain why it remains safer.
8. Be especially careful in these conflict cases:
    - 5-class expert says NoHall but no-hallucination verifier strongly says Hallucination.
    - 5-class expert says a hallucination subtype but no-hallucination verifier strongly says NoHall.
    - 5-class expert is uncertain between NoHall and a hallucination subtype.
9. Your job is to check whether rule_prior should be kept or safely overridden.
10. Output only one JSON object with keys: final_class, final_class_name, explanation.
11. If you override the rule prior, the explanation must explicitly say what visible evidence and which expert evidence justify the override.
12. final_class_name must be exactly one of: Artifacts, Generated textures, Missing textures, NoHall, Distortions.
13. explanation must be concise and mention both visual cues and expert evidence.

Domain verifier result:
{json.dumps(domain_result, ensure_ascii=False, indent=2)}

Hallucination 5-class expert result:
{json.dumps(hallucination_result, ensure_ascii=False, indent=2)}

No-hallucination verifier result:
{json.dumps(nohall_result, ensure_ascii=False, indent=2)}

Rule prior summary:
{json.dumps(rule_prior, ensure_ascii=False, indent=2)}
""".strip()

    def fallback_result(
        self,
        raw_text: str,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        rule_prior: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if rule_prior is None:
            rule_prior = self.compute_rule_prior(domain_result, hallucination_result, nohall_result)
        hall_probs = hallucination_result["probs"]
        hall_values = list(hall_probs.values())
        hall_pred = hallucination_result["pred_class"]
        nohall_prob = float(nohall_result["probs"]["NoHall"])
        hall_prob = float(nohall_result["probs"]["Hallucination"])

        if rule_prior["conflict_type"] == "strong_subtype_recovery":
            final_class = int(rule_prior["final_class"])
            explanation = (
                f"Fallback decision: the 5-class expert has a very strong and well-separated subtype prediction for "
                f"{HALLUCINATION_CLASSES[final_class]}, so the system preserves that subtype despite the no-hallucination verifier's near-certain NoHall score."
            )
        elif rule_prior["conflict_type"] == "strong_nohall_conflict" or nohall_prob >= 0.95:
            final_class = 3
            explanation = (
                f"Fallback decision: the domain verifier favors {domain_result['pred_dataset']}. "
                f"The no-hallucination verifier strongly supports NoHall ({nohall_prob:.3f}), "
                f"so the final decision is NoHall despite any conflicting 5-class logits."
            )
        elif rule_prior["conflict_type"] == "strong_hall_conflict" or (hall_pred == 3 and hall_prob >= 0.95):
            final_class = int(rule_prior["final_class"])
            explanation = (
                f"Fallback decision: the no-hallucination verifier strongly rejects NoHall "
                f"(Hallucination={hall_prob:.3f}), so the system selects the strongest non-NoHall "
                f"label, {HALLUCINATION_CLASSES[final_class]}."
            )
        elif rule_prior["strong_agreement"]:
            final_class = int(rule_prior["final_class"])
            explanation = (
                f"Fallback decision: both experts strongly agree on {HALLUCINATION_CLASSES[final_class]}, "
                f"so the final decision follows that agreement."
            )
        else:
            final_class = int(rule_prior["final_class"])
            explanation = (
                f"Fallback decision: the domain verifier favors {domain_result['pred_dataset']}. "
                f"The weighted rule prior combines the 5-class expert and the no-hallucination verifier, "
                f"yielding {HALLUCINATION_CLASSES[final_class]}."
            )

        return {
            "final_class": int(final_class),
            "final_class_name": HALLUCINATION_CLASSES[int(final_class)],
            "explanation": explanation,
            "raw_text": raw_text,
            "parse_failed": True,
            "arbiter_mode": "fallback_rule_prior",
            "rule_prior": rule_prior,
        }

    def parse_arbiter_output(
        self,
        raw_text: str,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        rule_prior: Dict[str, Any],
    ) -> Dict[str, Any]:
        cleaned = strip_code_fences(raw_text)
        parsed: Optional[Dict[str, Any]] = None

        try:
            parsed = json.loads(cleaned)
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except Exception:
                    parsed = None

        if not isinstance(parsed, dict):
            return self.fallback_result(raw_text, domain_result, hallucination_result, nohall_result, rule_prior=rule_prior)

        final_class = parsed.get("final_class")
        final_name = parsed.get("final_class_name")
        explanation = parsed.get("explanation")

        if not isinstance(final_class, int) or final_class not in HALLUCINATION_CLASSES:
            return self.fallback_result(raw_text, domain_result, hallucination_result, nohall_result, rule_prior=rule_prior)
        if final_name != HALLUCINATION_CLASSES[final_class]:
            final_name = HALLUCINATION_CLASSES[final_class]
        if not isinstance(explanation, str) or not explanation.strip():
            return self.fallback_result(raw_text, domain_result, hallucination_result, nohall_result, rule_prior=rule_prior)

        parsed["final_class_name"] = final_name
        parsed["raw_text"] = raw_text
        parsed["parse_failed"] = False
        return self.apply_consistency_rules(parsed, domain_result, hallucination_result, nohall_result, rule_prior)

    @torch.no_grad()
    def predict(
        self,
        image_path: str,
        domain_result: Dict[str, Any],
        hallucination_result: Dict[str, Any],
        nohall_result: Dict[str, Any],
        ffa_ca_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rule_prior = self.compute_rule_prior(domain_result, hallucination_result, nohall_result, ffa_ca_result=ffa_ca_result)
        if self.mode == "rule_only":
            return self.build_rule_only_result(rule_prior, domain_result, hallucination_result, nohall_result)

        prompt = self.build_prompt(domain_result, hallucination_result, nohall_result, rule_prior)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if process_vision_info is None:
            raise ImportError(
                "The bundled vision preprocessing helper is unavailable."
            )

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        model_device = self.model.device if hasattr(self.model, "device") else None
        if model_device is not None and str(model_device) != "cpu":
            inputs = inputs.to(model_device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        trimmed_ids = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return self.parse_arbiter_output(output_text, domain_result, hallucination_result, nohall_result, rule_prior)


def build_graph(
    domain_agent: DomainVerifierAgent,
    hallucination_agent: HallucinationExpertAgent,
    nohall_agent: NoHallVerifierAgent,
    arbiter_agent: ArbiterAgent,
    ffa_ca_agent: Optional[FFACAAgent] = None,
):
    def domain_verifier_node(state: PatchGraphState) -> PatchGraphState:
        return {"domain_result": domain_agent.predict(state["image_path"])}

    def hallucination_expert_node(state: PatchGraphState) -> PatchGraphState:
        domain_result = state["domain_result"]
        result = hallucination_agent.predict(state["image_path"], domain_result["pred_dataset"], input_path=state.get("input_path"))
        return {"hallucination_result": result}

    def nohall_verifier_node(state: PatchGraphState) -> PatchGraphState:
        domain_result = state["domain_result"]
        result = nohall_agent.predict(state["image_path"], domain_result["pred_dataset"])
        return {"nohall_result": result}

    def arbiter_node(state: PatchGraphState) -> PatchGraphState:
        result = arbiter_agent.predict(
            state["image_path"],
            state["domain_result"],
            state["hallucination_result"],
            state["nohall_result"],
            state.get("ffa_ca_result"),
        )
        return {"arbiter_result": result}

    def ffa_ca_node(state: PatchGraphState) -> PatchGraphState:
        if ffa_ca_agent is None:
            return {}
        result = ffa_ca_agent.predict(
            state["image_path"],
            state["domain_result"],
            state["hallucination_result"],
            state["nohall_result"],
        )
        return {"ffa_ca_result": result}

    builder = StateGraph(PatchGraphState)
    builder.add_node("domain_verifier_node", domain_verifier_node)
    builder.add_node("hallucination_expert_node", hallucination_expert_node)
    builder.add_node("nohall_verifier_node", nohall_verifier_node)
    builder.add_node("ffa_ca_node", ffa_ca_node)
    builder.add_node("arbiter_node", arbiter_node)

    builder.add_edge(START, "domain_verifier_node")
    builder.add_edge("domain_verifier_node", "hallucination_expert_node")
    builder.add_edge("hallucination_expert_node", "nohall_verifier_node")
    builder.add_edge("nohall_verifier_node", "ffa_ca_node")
    builder.add_edge("ffa_ca_node", "arbiter_node")
    builder.add_edge("arbiter_node", END)
    return builder.compile()


def flatten_result(state: PatchGraphState) -> Dict[str, Any]:
    domain_result = state.get("domain_result", {})
    hall_result = state.get("hallucination_result", {})
    nohall_result = state.get("nohall_result", {})
    arbiter_result = state.get("arbiter_result", {})
    return {
        "path": state.get("image_path"),
        "pred_dataset": domain_result.get("pred_dataset"),
        "pred_dataset_id": domain_result.get("pred_dataset_id"),
        "hallucination_pred": hall_result.get("pred_class_name"),
        "hallucination_pred_id": hall_result.get("pred_class"),
        "hallucination_probs": hall_result.get("probs"),
        "second_input": hall_result.get("second_input"),
        "nohall_pred": nohall_result.get("pred_binary"),
        "nohall_backbone": nohall_result.get("backbone"),
        "nohall_probs": nohall_result.get("probs"),
        "ffa_ca_pred": state.get("ffa_ca_result", {}).get("pred_class_name"),
        "ffa_ca_pred_id": state.get("ffa_ca_result", {}).get("pred_class"),
        "ffa_ca_confidence": state.get("ffa_ca_result", {}).get("confidence"),
        "ffa_ca_probs": state.get("ffa_ca_result", {}).get("probs"),
        "final_class": arbiter_result.get("final_class"),
        "final_class_name": arbiter_result.get("final_class_name"),
        "explanation": arbiter_result.get("explanation"),
        "arbiter_mode": arbiter_result.get("arbiter_mode"),
        "rule_conflict_type": (arbiter_result.get("rule_prior") or {}).get("conflict_type"),
        "arbiter_raw_text": arbiter_result.get("raw_text"),
        "arbiter_parse_failed": arbiter_result.get("parse_failed", False),
    }
