# 👁️ SAURON Engine — Every card has a name. SAURON finds it.

![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red.svg)
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Interface](https://img.shields.io/badge/UI-Gradio-orange.svg)
![Status](https://img.shields.io/badge/status-working_prototype-yellow.svg)

**SAURON Engine** is a computer-vision system that identifies
**Magic: The Gathering** cards from a camera feed or a photo — in real time,
offline-friendly, and without typing a single card name.

Point a camera at a pile of bulk cards and SAURON tells you what they are,
in any language the card was printed in, and logs them as a collection.
It is the visual scanner module of the **ManaFox ecosystem**: SAURON turns
physical cards into data, and that data feeds collection management and
automated deck building (KOMUGI).

> *Built by a collector, for the most tedious job in the hobby: cataloguing
> thousands of bulk cards one by one.*

---

## ✨ Why it matters

Every MTG player sits on boxes of unsorted bulk. Cataloguing them by hand
means searching each name in a database — hours of mechanical work before
the fun part (building decks) can even start.

SAURON collapses that to: **show the card → get the card**.

- ⚡ **Real-time identification** from a live camera feed, with a
  confidence-lock buffer that stabilises detections before accepting them.
- 🌍 **Multilingual by design:** a built translator maps card names across
  languages (~8.5 MB of name data), including both faces of double-faced
  cards, so a card printed in Spanish, German or Japanese resolves to the
  same canonical entry.
- 🧠 **Vision + text, not vision *or* text:** CLIP image embeddings propose
  the candidate, OCR reads the printed name, and fuzzy matching arbitrates.
  Each signal covers the other's failures (glare, sleeves, foreign prints).
- 📈 **It learns from corrections:** the Gradio refiner UI stores human
  fixes as an RLHF dataset (`dataset_rlhf/`), so every review session makes
  the next scan better.
- 🔌 **It feeds an ecosystem:** the scan log (`bulk_fast_scan.csv`) is the
  input for ManaFox collection management and for KOMUGI, a deck builder
  that builds decks from *your own scanned bulk* instead of an abstract
  card pool.

## 🔍 How it works

```mermaid
flowchart LR
    A[Camera / photo] --> B[OpenCV detection<br/>contour + perspective<br/>correction to 400x560]
    B --> C[CLIP ViT-B/32<br/>image embedding]
    C --> D[FAISS index<br/>visual candidates]
    B --> E[EasyOCR<br/>printed card name]
    E --> F[RapidFuzz match<br/>multilingual translator<br/>+ DFC face splitting]
    D --> G{Confidence lock<br/>frame buffer}
    F --> G
    G --> H[Identified card<br/>scan log CSV]
    H --> I[Refiner UI - Gradio<br/>human correction]
    I --> J[(RLHF dataset)]
    J -. improves .-> D
```

1. **Detection (OpenCV):** Canny edges + dilation find the card contour;
   the frame is perspective-corrected to a fixed 400×560 image, filtered
   by area and by the real MTG card aspect ratio.
2. **Visual match (CLIP + FAISS):** the corrected image is embedded with
   `clip-ViT-B-32` and searched against a FAISS index of known cards.
3. **Text match (EasyOCR + RapidFuzz):** the printed name is read and
   fuzzy-matched against the multilingual name dictionary.
4. **Confidence lock:** detections must remain stable over a small frame
   buffer before a card is accepted and written to the log — no flicker,
   no duplicates.
5. **Human refinement (Gradio):** `refiner_ui_realtime.py` lets a human
   confirm or correct identifications in real time; corrections become
   training signal, not waste.

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Vision | OpenCV (detection, perspective correction) |
| Embeddings | CLIP ViT-B/32 via SentenceTransformers |
| Vector search | FAISS |
| OCR | EasyOCR (GPU) |
| Matching | RapidFuzz |
| Interface | Gradio (real-time refiner UI) |
| Data | Scryfall card data, custom multilingual translator (JSON) |
| Language | Python 3 |

## 🚀 Quick start

```bash
# 1. Install dependencies
pip install faiss-cpu opencv-python easyocr sentence-transformers \
            rapidfuzz gradio pandas numpy pillow
# (use faiss-gpu if your environment supports it)

# 2. Build or update the local card database (not included in the repo)
python sauron_updater.py        # generates sauron_database.pkl

# 3. Run the refiner / scanner UI
python refiner_ui_realtime.py
```

> **Note:** `sauron_database.pkl` and other heavy model/database files are
> deliberately **not** in this repository (see `.gitignore`). Generate them
> locally with the updater before the first run. A GPU is strongly
> recommended — EasyOCR and CLIP are noticeably slower on CPU.

## 📁 Repository layout

```text
sauron-engine/
├── refiner_ui_realtime.py  # Main app: detection + CLIP/FAISS + OCR + Gradio UI
├── build_translator.py     # Builds the multilingual name translator
├── sauron_translator.json  # Card-name translator (~8.5 MB, incl. DFC faces)
├── sauron_updater.py       # Builds/updates the local card database and index
├── compress_sauron.py      # Compresses the database artefacts
├── patch_db.py             # Database maintenance patches
├── rescue_data.py          # Recovery of scan data
├── bulk_fast_scan.csv      # Log of scanned cards
├── dataset_rlhf/           # Human corrections collected by the refiner UI
└── archived_scripts/       # Earlier experiments, kept for reference
```

## 🗺️ Roadmap

SAURON started as this Python prototype and is growing into a production
module of the ManaFox ecosystem:

- [x] Real-time identification pipeline (vision + OCR + fuzzy arbitration)
- [x] Multilingual name resolution, including double-faced cards
- [x] Human-in-the-loop refinement with RLHF data capture
- [ ] Export integrations (ManaBox and other collection managers)
- [ ] Collector-number OCR as tie-breaker when the visual candidate is
      ambiguous
- [ ] Native C++ scanner inside a Capacitor app (the production SAURON),
      with this Python engine as the reference implementation
- [ ] Deeper KOMUGI integration: scanned bulk → playable, legal decks

Development is AI-assisted and test-driven: each iteration is prototyped
here, verified against real cards from a real collection, and only then
promoted into the ecosystem.

## 📌 Status

**Working prototype**, in active personal development. It already scans
and logs real cards end-to-end; accuracy work, export formats and the
native port are the current frontiers. This repository is the public
window into that work — code, translator data and the RLHF workflow are
shown as they are, not as a polished product demo.

## ⚖️ Notes & license

- Card names, images and game data belong to their respective owners; card
  data is sourced from Scryfall. This is an unofficial, personal project,
  not affiliated with or endorsed by Wizards of the Coast.
- **Proprietary — All Rights Reserved.** See [LICENSE](LICENSE). The code,
  indexes, translator data and RLHF datasets are publicly visible for
  reference and portfolio purposes only; no use, copying, modification,
  distribution or model training is permitted without prior written
  permission.
