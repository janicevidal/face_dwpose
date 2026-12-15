# Repository Guidelines

## Project Structure & Module Organization

This repository extends DWPose/MMPose for facial landmarks, head pose, mouth keypoints, and body contours.

- `mmpose/mmpose/`: models, codecs, datasets, transforms, and evaluation logic.
- `mmpose/configs/`: Python experiment configurations; dataset metadata lives in `_base_/datasets/`.
- `mmpose/tools/`: training and evaluation entry points; `mmpose/tests/` contains automated tests and fixtures.
- `dataset/`: annotation conversion, splitting, and visualization utilities.
- `demo/`: ONNX/MNN inference, tracking, Flask endpoints, and templates. `test/` contains manual inference and metrics utilities.
- `resources/`: documentation assets. `mmdeploy/` is a separate deployment checkout recorded as a Git submodule.

## Build, Test, and Development Commands

Set up compatible PyTorch/CUDA, MMCV, and MMEngine versions using `mmpose/docs/en/installation.md` and `mmpose/requirements/mminstall.txt`. Run these commands from `mmpose/`:

```bash
pip install -r requirements.txt
pip install -v -e .                 # Install the local package for development.
python -m pytest tests/test_codecs/ # Run a focused test group.
python -m pytest tests/             # Run the automated suite.
```

- `python tools/train.py CONFIG.py --work-dir work_dirs/RUN`: train an experiment.
- `python tools/test.py CONFIG.py CHECKPOINT.pth`: evaluate a checkpoint.
- `bash tools/dist_train.sh CONFIG.py 8`: train across eight GPUs.

Replace uppercase placeholders with actual paths or names. From the repository root, `cd demo && python flask_api_onnx.py` starts the webcam demo on port 8008; first configure its model paths and install Flask, OpenCV, and ONNX Runtime.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` functions/modules, and `PascalCase` classes. Follow adjacent OpenMMLab code. `mmpose/setup.cfg` configures YAPF, isort (79-column imports), and Flake8. Preserve descriptive experiment filenames containing task, input resolution, and model variant. Keep keypoint counts, ordering, flip indices, codecs, and inference decoding consistent.

## Testing Guidelines

Use pytest with the existing `unittest.TestCase` tests. Name files `test_*.py` under the corresponding `mmpose/tests/test_*` directory. Add regression tests for changed numerical behavior, shapes, or coordinate transforms. No coverage threshold is configured. Record manual model checks with configuration, checkpoint, dataset, and metrics; inspect overlays for landmark changes.

## Commit & Pull Request Guidelines

History favors short, date-prefixed subjects, such as `20260812 mouth kpts 38`; follow that pattern. Keep commits focused. PRs should explain the change, affected configurations, validation commands/results, and related issues when applicable. Include before/after overlays for visual changes.

## Data & Configuration

Replace machine-specific paths before running scripts. Keep datasets, weights, and generated outputs out of commits. `.gitignore` broadly excludes JSON, images, text files, and model formats; check exclusions before adding intentional fixtures or dependency files.
