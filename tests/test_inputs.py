import tempfile
import unittest
from pathlib import Path
from PIL import Image

from hallassess.assets import validate_checkpoints
from hallassess.inputs import asset_path, resolve_second_input
from hallassess.score import compute_hallucination_score


class InputContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.candidate = self.root / "candidate.png"
        Image.new("RGB", (32, 32), (10, 20, 30)).save(self.candidate)
        self.paired = self.root / "input.png"
        Image.new("RGB", (32, 32), (40, 50, 60)).save(self.paired)

    def test_explicit_pair_overrides_historical_placeholder(self):
        frozen = {"candidate.png": {"CCPs": {"type": "legacy_black_placeholder"}}}
        image, provenance = resolve_second_input(self.candidate, "CCPs", self.root, frozen,
                                                  input_path=self.paired)
        self.assertEqual(image.getpixel((0, 0)), (40, 50, 60))
        self.assertEqual(provenance["type"], "explicit_pair")

    def test_new_image_requires_a_pair(self):
        with self.assertRaisesRegex(ValueError, "--input-image"):
            resolve_second_input(self.candidate, "CCPs", self.root, {})

    def test_known_black_placeholder_is_explicit(self):
        frozen = {"candidate.png": {"CCPs": {"type": "legacy_black_placeholder"}}}
        image, provenance = resolve_second_input(self.candidate, "CCPs", self.root, frozen,
                                                  candidate_size=(32, 24))
        self.assertEqual(image.size, (32, 24))
        self.assertEqual(image.getbbox(), None)
        self.assertEqual(provenance["source"], "frozen_main_experiment")

    def test_missing_pair_raises_instead_of_returning_black(self):
        with self.assertRaises(FileNotFoundError):
            resolve_second_input(self.candidate, "CCPs", self.root, {},
                                 input_path=self.root / "absent.png")

    def test_historical_crop_coordinate_order(self):
        full = Image.new("RGB", (256, 256))
        full.putdata([(x, y, 7) for y in range(256) for x in range(256)])
        full.save(self.paired)
        frozen = {"candidate.png": {"Microtubules": {
            "type": "crop", "path": "input.png", "x_center": 80, "y_center": 40, "patch_size": 32}}}
        image, _ = resolve_second_input(self.candidate, "Microtubules", self.root, frozen)
        self.assertEqual(image.size, (32, 32))
        self.assertEqual(image.getpixel((0, 0)), (24, 64, 7))

    def test_asset_path_cannot_escape(self):
        with self.assertRaises(ValueError):
            asset_path(self.root, "../outside.png")
        with self.assertRaises(ValueError):
            asset_path(self.root, str(self.paired))

    def test_missing_complete_system_assets_rejected(self):
        with self.assertRaisesRegex(FileNotFoundError, "ffa_ca_bundle"):
            validate_checkpoints(self.root)

    def test_score_definition_and_bounds(self):
        self.assertAlmostEqual(compute_hallucination_score({"Hallucination": 0.8}, {"NoHall": 0.25}), 0.6)
        self.assertEqual(compute_hallucination_score({"Hallucination": 1.0}, {"NoHall": 1.0}), 0.0)
        self.assertEqual(compute_hallucination_score({"Hallucination": 2.0}, {"NoHall": 0.0}), 1.0)


if __name__ == "__main__":
    unittest.main()
