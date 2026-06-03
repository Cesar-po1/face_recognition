# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Install (required before anything works — dlib must be pre-installed):**
```bash
pip install .
# dlib prerequisite: https://gist.github.com/ageitgey/629d75c1baac34dfa5ca2a1928a7aeaf
# face_recognition_models must also be installed:
pip install git+https://github.com/ageitgey/face_recognition_models
```

**Run tests:**
```bash
python setup.py test
# or a single test:
python -m pytest tests/test_face_recognition.py::Test_face_recognition::test_face_encodings
```

**Lint:**
```bash
flake8 face_recognition tests
```

**Run all environments (tox):**
```bash
tox
```

**Docker (avoids manual dlib setup):**
```bash
docker-compose up --build
```

## Architecture

This is a thin Python wrapper around [dlib](http://dlib.net/)'s C++ face recognition models. All ML logic lives in dlib; this library just exposes a clean Python API on top of it.

### Module layout

- **`face_recognition/api.py`** — the entire library surface. All public functions live here. On import, it eagerly loads four dlib model objects at module level (HOG face detector, 5-point pose predictor, 68-point pose predictor, ResNet face encoder). These are global singletons; there is no class or stateful object to manage.
- **`face_recognition/__init__.py`** — re-exports the seven public API functions from `api.py`.
- **`face_recognition/face_recognition_cli.py`** — `face_recognition` CLI entry point (Click). Reads a folder of named reference images, encodes them, then compares against unknown images. Supports multi-CPU via `multiprocessing` with `forkserver` context (required on macOS).
- **`face_recognition/face_detection_cli.py`** — `face_detection` CLI entry point (Click). Simpler: just locates faces and prints bounding boxes.

### Key data flow

1. `load_image_file()` → numpy array (H×W×3, uint8, RGB)
2. `face_locations()` → list of `(top, right, bottom, left)` tuples (CSS order)
3. `face_encodings()` → list of 128-d numpy float arrays (one per face)
4. `compare_faces()` / `face_distance()` → identity matching via Euclidean distance (threshold 0.6 by default)

`face_encodings()` internally calls `_raw_face_landmarks()` to align faces before encoding — the landmark model is used for alignment, not just feature display.

### Detection models

Two detection back-ends exist; the choice propagates through `_raw_face_locations()`:
- `"hog"` (default) — CPU-friendly, uses dlib's frontal face detector
- `"cnn"` — more accurate, requires GPU/CUDA for real-time speed; uses `cnn_face_detector`

`batch_face_locations()` only works with the CNN model and is intended for GPU batch processing.

### CLI name-to-identity mapping

The `face_recognition` CLI derives identity labels from **image filenames** (without extension) in the known-people folder. There is no database or config — the filesystem *is* the identity store.

### Dependencies

- `dlib` — C++ extension; must be compiled from source with optional CUDA support for GPU use
- `face_recognition_models` — separate pip package containing the pre-trained `.dat` model files
- `Pillow` — image loading (converted to numpy before passing to dlib)
- `numpy` — all face encodings are numpy arrays; distance math uses `np.linalg.norm`
- `Click` — CLI framework for both command-line tools
