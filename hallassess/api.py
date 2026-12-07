"""Public API for the complete main-experiment inference pipeline."""
import json
import os
from pathlib import Path

from .assets import validate_checkpoints
from .score import compute_hallucination_score


class HallAssess:
    """Domain routing → five-class/binary experts → FFA+CA → hybrid Qwen arbiter."""

    def __init__(self, assets=None, device="auto", max_new_tokens=256):
        assets = assets or os.environ.get("HALLASSESS_ASSETS")
        if not assets:
            raise ValueError("Specify assets=... or set HALLASSESS_ASSETS to HallAssess-Assets.")
        self.assets = Path(assets).expanduser().resolve()
        validate_checkpoints(self.assets)
        import torch
        from .agents import (ArbiterAgent, DomainVerifierAgent, FFACAAgent,
                             HallucinationExpertAgent, NoHallVerifierAgent, build_graph)
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable. Use device='cpu' explicitly.")
        self.device = device
        checkpoints = self.assets / "checkpoints"
        backbone = str(checkpoints / "blip-image-captioning-base")
        self.domain_agent = DomainVerifierAgent(checkpoints / "domain_splits_6classes", device)
        self.hallucination_agent = HallucinationExpertAgent(
            checkpoints / "blip_v2_results2", self.assets / "data/DataHallPatch",
            self.assets / "data/LR", backbone, device)
        self.hallucination_agent.asset_dir = self.assets
        frozen = self.assets / "metadata/main_evaluation_second_inputs.json"
        self.hallucination_agent.reference_manifest = json.loads(frozen.read_text()) if frozen.is_file() else {}
        self.nohall_agent = NoHallVerifierAgent(checkpoints / "nohallverifier_expert_native", backbone, device)
        self.ffa_ca_agent = FFACAAgent(str(checkpoints / "ffa_ca/ffa_ca_bundle.pt"), device)
        self.arbiter_agent = ArbiterAgent(str(checkpoints / "qwen_model"), device_map=device,
                                          max_new_tokens=max_new_tokens, mode="hybrid")
        self.graph = build_graph(self.domain_agent, self.hallucination_agent,
                                 self.nohall_agent, self.arbiter_agent, self.ffa_ca_agent)

    def infer_image(self, image_path, input_path=None):
        import torch
        from .agents import flatten_result
        image_path = str(Path(image_path).expanduser().resolve())
        input_path = str(Path(input_path).expanduser().resolve()) if input_path else None
        with torch.inference_mode():
            state = self.graph.invoke({"image_path": image_path, "input_path": input_path})
        result = flatten_result(state)
        hall = state["hallucination_result"]["probs"]
        binary = state["nohall_result"]["probs"]
        result["hallucination_score"] = compute_hallucination_score(binary, hall)
        result["hallucination_score_terms"] = {
            "nohall_hallucination_prob": float(binary.get("Hallucination", 0.0)),
            "five_class_non_nohall_prob": 1.0 - float(hall.get("NoHall", 0.0))}
        result["hallucination_score_formula"] = "P_nohall_verifier(Hallucination) * P_five_class(Non_NoHall)"
        return result

    def infer_batch(self, image_paths, input_paths=None):
        image_paths = list(image_paths)
        if input_paths is None:
            input_paths = [None] * len(image_paths)
        else:
            input_paths = list(input_paths)
            if len(input_paths) != len(image_paths):
                raise ValueError("image_paths and input_paths must have equal lengths.")
        return [self.infer_image(image, paired) for image, paired in zip(image_paths, input_paths)]
