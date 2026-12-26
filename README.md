# sauron-engine — MTG Card Scanner (Prototype)

![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red.svg)
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Status](https://img.shields.io/badge/status-prototype-yellow.svg)

A computer-vision prototype that identifies **Magic: The Gathering** cards
from a camera feed or a photo, and logs them as a personal collection.

`sauron-engine` is the Python prototype of **SAURON**, the visual scanner
module of the ManaFox ecosystem: photo → card → collection, with export in
mind for collection managers such as ManaBox.

## How it works

1. **Card detection (OpenCV):** the frame is normalised, edges are detected
   (Canny + dilation) and the card contour is perspective-corrected to a
   fixed 400×560 working image, filtered by area and aspect ratio.
2. **Visual identification (CLIP + FAISS):** the corrected image is embedded
   with `clip-ViT-B-32` (SentenceTransformers) and matched against a FAISS
   index of known cards (`sauron_database.pkl`).
3. **Text confirmation (EasyOCR):** the card name is read with OCR and
   fuzzy-matched (RapidFuzz) against a multilingual name dictionary, which
   also splits double-faced cards (`//`) into their faces.
4. **Confidence lock:** detections are stabilised over a small frame buffer
   before a card is accepted and written to the scan log.
5. **Refiner UI (Gradio):** `refiner_ui_realtime.py` provides a real-time
   review interface; human corrections are stored under `dataset_rlhf/` as
   an RLHF dataset to improve future matching.

## Repository layout

```text
sauron-engine/
├── refiner_ui_realtime.py  # Main app: detection + CLIP/FAISS + OCR + Gradio UI
├── build_translator.py     # Builds the multilingual name translator
├── sauron_translator.json  # Card-name translator (~8.5 MB, incl. DFC faces)
├── sauron_updater.py       # Updates the local card database / index
├── compress_sauron.py      # Compresses the database artefacts
├── patch_db.py             # Database maintenance patches
├── rescue_data.py          # Recovery of scan data
├── bulk_fast_scan.csv      # Log of scanned cards
├── dataset_rlhf/           # Human corrections collected by the refiner UI
└── archived_scripts/       # Earlier experiments, kept for reference
```

## Requirements

- Python 3, with `faiss`, `opencv-python`, `easyocr`, `sentence-transformers`,
  `rapidfuzz`, `gradio`, `pandas`, `numpy` and `Pillow`.
- A prebuilt `sauron_database.pkl` (card index) in the repository root.
  **This file is not included in the repository** (it is listed in
  `.gitignore`, together with other heavy model/database files): build
  or update it locally with `sauron_updater.py` before running the app.
- A GPU is strongly recommended: EasyOCR and CLIP run noticeably slower on CPU.

## Status

This is a **working prototype**, not the final SAURON. In the ManaFox
ecosystem design, the production scanner is planned as a native C++ module
inside a Capacitor app, using the collector number (OCR) only when the
visual candidate is ambiguous. This repository is where that design was
tested and proven in Python first.

## Notes

- Card names, images and game data belong to their respective owners; card
  data is sourced from Scryfall. This is an unofficial, personal project,
  not affiliated with or endorsed by Wizards of the Coast.

## License

Proprietary — **All Rights Reserved**. See [LICENSE](LICENSE).
The code, indexes, translator data and RLHF datasets are publicly visible
for reference and portfolio purposes only; no use, copying, modification,
distribution or model training is permitted without prior written permission.
