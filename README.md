# A Hallucination Assessment Agent for AI-Reconstructed Fluorescence Microscopy Image

HallAssess is a multi-agent framework for assessing hallucinations in microscopy image restoration, including super-resolution and denoising. It combines domain-specific visual experts with a vision-language arbiter to provide a hallucination category, a continuous score, and an explanation.

## Installation

The reference environment uses Python 3.10 and PyTorch 2.5.1. A CUDA-capable GPU is recommended.

```bash
git clone https://github.com/locokun/HallAssess.git
cd HallAssess

conda create -n hallassess python=3.10 -y
conda activate hallassess

python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The command above installs the CUDA 12.1 build. For another CUDA version or CPU use, select the corresponding build from the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251).

## Data and checkpoints

[Download the dataset from Google Drive](https://drive.google.com/file/d/1sqvr17WWENHJTAKdEm6Zln-C9g-OlKUH/view?usp=sharing).

The dataset contains 9,868 annotated fluorescence microscopy images covering super-resolution and denoising. Annotations are provided in `annotations.csv`.

Extract `HallAssess-dataset.zip` and `HallAssess-checkpoints.zip` into the same directory. They share the `HallAssess-Assets` root folder:

```bash
mkdir -p assets
unzip /path/to/HallAssess-dataset.zip -d assets
unzip /path/to/HallAssess-checkpoints.zip -d assets
export HALLASSESS_ASSETS="$(pwd)/assets/HallAssess-Assets"
```

The resulting layout should be:

```text
assets/HallAssess-Assets/
├── checkpoints/
├── data/
├── metadata/
│   ├── main_evaluation.csv
│   └── main_evaluation_second_inputs.json
├── annotations.csv
├── CHECKSUMS_DATA.csv
└── CHECKSUMS_CHECKPOINTS.csv
```

Check that the required files are present:

```bash
python verify_assets.py --assets "$HALLASSESS_ASSETS"
```

All models load from local checkpoints; no API key is required. Set `HALLASSESS_ASSETS` again when starting a new shell, or supply `--assets /path/to/HallAssess-Assets` with each run.

## Run HallAssess

### Main experiments

Run the model on the supplied evaluation list:

```bash
python infer.py \
  --manifest "$HALLASSESS_ASSETS/metadata/main_evaluation.csv" \
  --output results/main_evaluation.jsonl \
  --device cuda:0
```

The accompanying input mapping is loaded automatically for these samples. Add `--limit 1` for a quick example, or use `--device cpu` to run on CPU. Choose a new output filename for each run.

### Your own images

Provide a restored image patch and its corresponding low-resolution or noisy input patch:

```bash
python infer.py \
  --image /path/to/restored.png \
  --input-image /path/to/input.png \
  --output results/sample.jsonl \
  --device cuda:0
```

For multiple images, create a CSV with `image_path` and `input_path` columns; `sample_id` is optional:

```csv
sample_id,image_path,input_path
sample_001,/path/to/restored_001.png,/path/to/input_001.png
sample_002,/path/to/restored_002.png,/path/to/input_002.png
```

```bash
python infer.py --manifest image_pairs.csv --output results/batch.jsonl --device cuda:0
```

Absolute image paths are supported. Relative image paths in a CSV are resolved against `HALLASSESS_ASSETS`.

## Output

Results are saved as JSONL, with one record per image. The main fields are:

| Field | Description |
| --- | --- |
| `final_class_name` | Predicted category: Artifacts, Generated textures, Missing textures, NoHall, or Distortions. |
| `hallucination_score` | A score between 0 and 1; higher values indicate stronger hallucination evidence. |
| `explanation` | An explanation of the assessment. |
| `pred_dataset` | Predicted image domain used to select the visual experts. |

`NoHall` denotes no detected hallucination. The hallucination score is distinct from the probability of the final category.

## License

The code is released under the [MIT License](LICENSE). See [third-party licenses](THIRD_PARTY_LICENSES.md) for attribution. Datasets and pretrained model weights are governed by their respective licenses.
