# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Quick Reference (Read First)

**Critical Rules:**
- **Format ordering**: YOLO → LabelMe → COCO (applies everywhere: enums, imports, docs, CLI help, specs)
- **Module ordering**: Analyse → Convert → Visualize → Evaluate (applies everywhere: imports, docs, CLI help)
- **Zero cross-dependencies**: Analyse/Convert/Visualize/Evaluate modules cannot import from each other

**Architecture Constraint Summary:**
```
CLI → Analyse/Convert/Visualize/Evaluate → Label → util/logging
     (zero cross-dependency between sibling modules)
```

**Common Tasks:**
- Adding features affecting specs: Update spec to target state → implement → verify conformance
- Development: Run test/lint/typecheck — see "Development Commands" section

**Critical Implementation Details:**
- Coordinate semantics depend on `DatasetAnnotations.format` (see "Coordinate Systems" section)
- RLE encoding: Always `latin1`, never `utf-8` for byte↔string conversion
- Handlers store coordinates in format-native representation (no unified internal model)
- COCO `write_one()` raises `NotImplementedError` (always batch output)

## Project Overview

DataFlow-CV is a computer vision dataset processing library for dataset analysis, format conversion, visualization, and evaluation between YOLO, LabelMe, and COCO annotation formats. It provides both a Python API and a command-line interface (CLI) with `analyse`, `convert`, `visualize`, and `evaluate` subcommands.

The project follows a modular architecture with clear separation between format handlers, analysers, converters, visualizers, evaluators, and utilities. Each handler stores coordinates in its format's native representation — see `DatasetAnnotations.format` to determine coordinate semantics.

## Public Surface

The public surface defines what is **user-visible** — it determines which changes enter CHANGELOG and how they affect semver (commit & release skills read this section):

- **CLI**: the `dataflow-cv` command tree, subcommands, and options (`dataflow/cli/`)
- **Python API**: names exported in `__all__` of `dataflow/__init__.py` and each submodule's `__init__.py` (`label` / `analyse` / `convert` / `visualize` / `evaluate` / `util`)
- **Behavior contracts**: format / metric / interface contracts in `specs/` and the user manual `docs/en|zh/`

Everything else is **internal** (handler internals, converter state, private helpers, log formatting) — internal changes do not enter CHANGELOG and do not affect semver.

## Specifications

The `specs/` directory contains the **canonical specifications** — the single source of truth for SDD Agent development. It is organized into three layers:

```
specs/
├── evaluate/                       # WHAT — evaluation metric contracts
│   ├── index.md                    # Evaluate layer overview + conventions
│   ├── spec_evaluate_fundamentals.md  # IoU, matching rules, TP/FP/FN
│   ├── spec_evaluate_metrics.md       # P/R/F1, AP/mAP/AR, scale stratification
│   └── spec_evaluate_tasks.md         # Detection vs segmentation, COCO 12 metrics
│
├── formats/                        # WHAT — external data format contracts
│   ├── index.md                    # Formats layer overview
│   ├── spec_yolo_format.md         # YOLO .txt format authority
│   ├── spec_labelme_format.md      # LabelMe .json format authority
│   ├── spec_coco_format.md         # COCO .json format authority
│   └── spec_conversion.md          # Conversion rules (coordinate transforms, category mapping)
│
└── modules/                        # HOW — internal module architecture & interface contracts
    ├── index.md                    # Modules layer overview + dependency diagram
    ├── spec_label.md               # Label module (data models + handler interface)
    ├── spec_analyse.md             # Analyse module (BaseAnalyser, stats, split, filter, partition, sample, auto-detection)
    ├── spec_convert.md             # Convert module (pipeline, converters, RLE)
    ├── spec_visualize.md           # Visualize module (rendering pipeline, ColorManager, interaction)
    ├── spec_evaluate.md            # Evaluate module (evaluation pipeline, API, data models)
    ├── spec_cli.md                 # CLI module (command signatures, exit codes, decorators)
    └── spec_logging.md             # Logging module (LogManager, LogConfig, format helpers)
```

### Architecture Constraint (from specs/modules/index.md)

```
┌──────────────────────────────────────────────────────────────┐
│                           CLI                                 │
│  (passes LogConfig to modules; click.echo() for terminal UI)  │
└──┬──────────┬──────────────┬──────────────┬──────────────────┘
   │          │              │              │
   ▼          ▼              ▼              ▼
┌──────────────┐ ┌────────┐ ┌──────────┐ ┌──────────┐
│   Analyse    │ │Convert │ │Visualize │ │Evaluate  │
│(introspection)│ │(pipeline)│ │(rendering)│ │(metrics) │
│  LogManager  │ │LogMgr  │ │LogMgr    │ │LogMgr    │
└──────┬───────┘ └──┬─────┘ └────┬─────┘ └────┬─────┘
       │            │            │            │
       │   ZERO CROSS-DEPENDENCY │            │
       │            │            │            │
       ▼            ▼            ▼            ▼
┌──────────────────────────────────────────────────────────────┐
│                         Label                                 │
│  Data Models + Handlers (receive logger from caller)          │
└──────────────────────────────────────────────────────────────┘
       │            │            │            │
       └────────────┼────────────┼────────────┘
                    │            │
                    ▼            ▼
┌──────────────────────────────────────────────────────────────┐
│                    util/logging.py                             │
│  LogManager + format helpers (shared infrastructure)           │
└──────────────────────────────────────────────────────────────┘
```

**Hard constraints:**
1. **Analyse ↔ Convert/Visualize/Evaluate**: Zero dependency. Analyse does not import from any of them, and vice versa.
2. **Convert ↔ Visualize**: Zero dependency. They do not import from each other.
3. **Evaluate ↔ Convert**: Zero dependency. They do not import from each other.
4. **Evaluate ↔ Visualize**: Zero dependency. They do not import from each other.
5. **Analyse → Label**: Analysers import handlers and models only through public interfaces.
6. **Convert → Label**: Converters import handlers and models only through public interfaces.
7. **Visualize → Label**: Visualizers import handlers and models only through public interfaces.
8. **Evaluate → Label**: Evaluators import COCO handler and models only through public interfaces.
9. **CLI → Analyse/Convert/Visualize/Evaluate**: CLI commands only call module public APIs. CLI must NOT import label handlers or pycocotools directly.
10. **Logging ownership**: All log output is produced by modules, not CLI. CLI passes `LogConfig` to module constructors and uses `click.echo()` for terminal UI.

### Specs vs CLAUDE.md

- **CLAUDE.md** (this file) is loaded automatically every session — it carries **high-frequency rules** needed for every code change: architecture constraints, ordering conventions, critical gotchas. It is the always-online reference.
- **Specs** are loaded on demand for specific tasks — they are the **authoritative contracts** for external formats, evaluation metrics, and module interfaces. When a spec and code disagree, the spec wins.
- CLAUDE.md and specs serve different consumption modes: one is always in context, the other is looked up when needed. Neither replaces the other.

**What belongs where:**

| | CLAUDE.md (always-online) | specs/ (on-demand) |
|---|---|---|
| **Architecture constraints** | ✅ Module boundaries, dependency rules | ✅ Detailed interface contracts |
| **Ordering conventions** | ✅ Format & module ordering rules | — |
| **Critical gotchas** | ✅ Cross-cutting surprises (RLE, coords, validation) | ✅ Format-specific edge cases |
| **Git workflows** | ✅ Config section (`## Maestro Configuration`) | — |
| **External formats** | ❌ (defer to specs) | ✅ YOLO/LabelMe/COCO contracts |
| **Metric definitions** | ❌ (defer to specs) | ✅ mAP, P/R/F1, matching rules |
| **Conversion rules** | ❌ (defer to specs) | ✅ Coordinate transforms, category mapping |
| **Implementation history** | ✅ "Previously X was Y, now Z" (gotcha context) | ❌ (specs describe target state only) |

### Spec Maintenance

**SDD hard rules:**

1. **Invoke `/maestro:spec` before any edit to `specs/` files** — if the plugin is installed, the methodology must be loaded before touching spec content; without it, apply the rules below directly.
2. **Spec-first ordering**: any feat/fix that affects a contract documented in `specs/` must (a) update the affected spec to the target state **before** implementing, (b) verify the implementation against the spec **after** coding (conformance check), and (c) list the affected spec files in the commit body.

### dataflow-cv Skill: Public Surface & Rebase Procedure

The dataflow-cv skill (claude-skills repo) documents only the [Public Surface](#public-surface) — internal implementation details (handler state, converter internals) never flow in; only user-visible behavior does.

**Skill rebase procedure** (every release that changes the CLI/API surface): ① run each group's `--help` to capture the real tree/flags → ② diff the skill's Python API section against the `__all__` exports → ③ walk CHANGELOG feat/fix entries into the behavior layer → ④ spot-check `docs/api.md` signatures against the code, writing drift back into the docs.

## Maestro Configuration

{{AI_MODEL_NAME}} = deepseek-v4-pro[1m]
{{AI_MODEL_EMAIL}} = noreply@deepseek.com
{{REPO_URL}} = https://github.com/zjykzj/DataFlow-CV
{{PACKAGE_NAME}} = dataflow

**Commit attribution**: the repo is developed by the deepseek-v4-pro[1m] + Claude Code combo — every commit body must end with both lines:

```
Co-Authored-By: deepseek-v4-pro[1m] <noreply@deepseek.com>
Co-Authored-By: Claude Code <noreply@anthropic.com>
```

**Commit workflow**: follow the `/maestro:commit` conventions on every commit — invoke the skill (it maintains CHANGELOG and attribution automatically) or, for direct `git commit` calls, apply its rules manually: conventional commit type, both Co-Authored-By lines, and user-facing changes (feat/fix/docs/chore) must update `## [Unreleased]` in the same commit series.

### Version Bump Locations

| # | File | Field |
|---|------|-------|
| 1 | `pyproject.toml` | `version = "X.Y.Z"` |
| 2 | `dataflow/__init__.py` | `__version__ = "X.Y.Z"` |
| 3 | `CHANGELOG.md` | `## [X.Y.Z] - YYYY-MM-DD` section header |

## Architecture

### Format Ordering Convention

When YOLO, LabelMe, and COCO appear together in any listing (docs, enums, imports, CLI help, tables, `__all__`, etc.), they **must** follow this order:

```
YOLO → LabelMe → COCO
```

**Rationale**: Progression from simplest (YOLO: plain `.txt`, per-image) to medium (LabelMe: `.json` per-image) to most complex (COCO: single `.json` for entire dataset). This reduces cognitive load for newcomers and provides a consistent reading experience across the entire codebase.

**Where this applies:**
- `AnnotationFormat` enum member order in `models.py`
- Docstrings and comments listing all three formats
- Import order and `__all__` ordering in `__init__.py` files
- CLI top-level command group registration order (controls top-level `--help` output via `NaturalOrderGroup`; note the `convert`/`visualize`/`analyse` subcommand groups are plain `click.Group`, so their `--help` lists subcommands alphabetically)
- Spec documents (both Formats and Modules layers)
- README and other user-facing documentation

**Where this does NOT apply:**
- Format-specific files where self-reference is natural (e.g., `spec_coco_format.md` comparison tables start with COCO)
- Conversion direction descriptions that follow an actual pipeline sequence

### Module Ordering Convention

When Analyse, Convert, Visualize, and Evaluate appear together in any listing (docs, tables, `--help` output, imports, etc.), they **must** follow this order:

```
Analyse → Convert → Visualize → Evaluate
```

**Rationale**: Logical workflow progression — **Analyse** inspects and prepares your dataset (stats, split), **Convert** transforms data into the format you need, **Visualize** lets you inspect it to verify correctness, and **Evaluate** computes metrics on model predictions against ground truth. This maps directly to the user's mental pipeline: prepare data → transform → verify → measure.

**Where this applies:**
- README sections and the feature table
- CLI top-level command order in `--help` output (registration order = display order via `NaturalOrderGroup`)
- Spec documents (Modules layer ordering, reading order)
- Import order and docstring listings

**Where this does NOT apply:**
- Individual module specs where self-reference is natural (e.g., `spec_visualize.md` discusses its own pipeline without referencing Evaluate first)

### Analyse Module (`dataflow/analyse/`)

The Analyse module provides dataset introspection and preparation — statistics and train/test splitting. It depends only on the Label module.

- **Format auto-detection**: The label path is inspected to determine YOLO / LabelMe / COCO automatically. See `utils.detect_format()` for the detection rules. All handlers are created with `strict_mode=False` — analysis is read-only and lenient with imperfect data.
- **`StatsAnalyser`**: Reads all annotations via `handler.read()`, counts total files/annotations, tallies per-class counts. Output ordering: class-file order (if provided) > `--sort-by` (`id`/`count`) + `--descending/--ascending` (default: class_id ascending). Pose datasets additionally produce `StatsResult.keypoint_stats` (per-class instances/k/labeled%/visible%/occluded/missing + per-keypoint labeling rates; contract: `spec_analyse.md` §3.2a). `kpts_config` supplies keypoint names and — for **YOLO sources** — also enables pose-row parsing (`pose=True` on the handler; without it YOLO pose rows are unparseable in stats).
- **`SplitAnalyser`**: Splits dataset into train/val with deterministic shuffling. Supports three modes (auto-detected): labels-only, images-only, or both. Only YOLO and LabelMe formats (not COCO). Labels-only mode is pure file-level — no annotation parsing. Both mode matches images to labels by file stem. Supports `--move` for relocating files instead of copying.
- **`PartitionAnalyser`**: Partitions dataset into N roughly-equal subsets. Supports three modes and optional shuffle. YOLO/LabelMe only.
- **`FilterAnalyser`**: Filters annotations by category, remapping class IDs to match a target class file. Supports all three formats (YOLO/LabelMe/COCO).
- **`SampleAnalyser`**: Collects N files from a dataset. Supports three modes (labels-only, images-only, both), random (`--shuffle`) or sequential (`--no-shuffle`) selection, and `--move`. Pure file-level operation — no annotation parsing. YOLO/LabelMe only.
- **`AnalysisResult`**: Shared result container (`success`, `data`, `errors`, `warnings`, `log_path`). `StatsResult` / `SplitResult` / `PartitionResult` / `FilterResult` / `SampleResult` provide domain-specific fields.

```
Analyse pipeline (StatsAnalyser):
Label Path → detect_format() → create_handler(strict_mode=False) → handler.read() → DatasetAnnotations → count → AnalysisResult

Analyse pipeline (SplitAnalyser — file-level, YOLO/LabelMe):
label_dir → detect_format() → list files by extension → shuffle → split by ratio → copy/move to train/val → AnalysisResult

Analyse pipeline (SampleAnalyser — file-level, YOLO/LabelMe):
label_dir/image_dir → detect_format() → list files → shuffle (or not) → take N → copy/move to output_dir → AnalysisResult
```

### Data Flow Pipeline

**Batch path (used by Analyse→Stats, Convert→COCO, Evaluate):**
```
Source Format → Handler.read() → DatasetAnnotations → analyse stats | Converter.convert_annotations() | Evaluator.evaluate() → Target Handler.write() → Target Format
```

**Streaming path (used by Visualize, Convert→YOLO/LabelMe):**
```
Source Format → Handler.iter_images() → ImageAnnotation → _convert_single_image() | Handler.write_one() → Target Format
```

### Core Data Model (`dataflow/label/models.py`)

- `DatasetAnnotations`: Top-level container (images list, categories dict, `format` field, dataset_info). `format` defines coordinate semantics.
- `ImageAnnotation`: Per-image data (width, height, objects list, image_path, image_id)
- `ObjectAnnotation`: Single annotation (class_id, class_name, optional `BoundingBox` / `Segmentation` / `Keypoints`, is_crowd flag; at least one of the three must be set)
- `BoundingBox`: Coordinates in **format-native** representation. See `DatasetAnnotations.format`:
  - `YOLO`: `(x, y)` = center, `(width, height)` = normalized [0,1]
  - `LABELME`: `(x, y)` = top-left, `(width, height)` = absolute pixels
  - `COCO`: `(x, y)` = top-left, `(width, height)` = absolute pixels
- `Segmentation`: Polygon points in native coordinates (normalized for YOLO, absolute pixels for LabelMe/COCO)
- `Keypoints`: Pose keypoints — `points` (native coords, same semantics as Segmentation) + parallel `visibility` list (0 = not labeled, 1 = labeled but not visible, 2 = labeled and visible). `count_labeled()` (v > 0) is the source of COCO `num_keypoints`. Readers normalize v=0 coordinates to (0, 0).

### Annotation Handlers (`dataflow/label/`)

- `BaseAnnotationHandler`: Abstract base with `read()`, `write()`, `write_one()`, `validate()`, `iter_images()` methods. Takes `strict_mode` (default True) and `logger` (received from caller's `LogManager`).
  - `read()`: Batch load — returns `DatasetAnnotations` (all data in memory). Used by Convert (batch path), Evaluate.
  - `iter_images()`: Streaming iterator — yields `ImageAnnotation` one at a time. Used by Visualize, Convert (streaming path). Lower memory, faster first-image latency.
  - `write()`: Batch write — writes entire `DatasetAnnotations` to target format (e.g., COCO JSON).
  - `write_one()`: Single-image write — writes one `ImageAnnotation` to target format. Used by Convert streaming path for per-file output (YOLO `.txt`, LabelMe `.json`). COCO handler raises `NotImplementedError` (always batch).
- `YoloHandler(label_dir, class_file, image_dir, pose=False, **kwargs)`: Reads/writes `.txt` files (one per image). Supports detection (`class_id x y w h`), segmentation (`class_id x1 y1 x2 y2 ...`), and pose (`class_id cx cy w h px1 py1 pv1 ...`, 5+3k tokens) — pose mode is explicit (see gotcha #47), k inferred from the first row and fixed per dataset.
- `LabelMeHandler(label_dir, class_file=None, kpts_config=None, **kwargs)`: Reads/writes per-image `.json` files. Pose convention: `point` shapes (keypoint-name labels) + a `rectangle` (class + bbox) sharing a `group_id` per instance (see gotcha #49); `kpts_config` (YAML) provides keypoint-name ordering.
- `CocoHandler(annotation_file, do_rle=None, prediction=False, **kwargs)`: Reads/writes a single COCO JSON file. Supports polygon and RLE segmentation; multi-segment polygons and all RLE contours are merged into one outline at read time (see gotcha #45). Reads/writes the `keypoints` field and recomputes `num_keypoints` on write; category `keypoints`/`skeleton` metadata round-trips via `dataset_info["categories_meta"]` (see gotcha #50). `write_one()` raises `NotImplementedError` — COCO is always batch output. When `prediction=True`, `write()` outputs a plain JSON list of annotation dicts (prediction format, Variant B per `spec_coco_format.md` §9.1) instead of a full COCO dict.

### Converters (`dataflow/convert/`)

**Two pipelines**, auto-selected by `BaseConverter.convert()` based on target format:

| Pipeline | Method | When Used |
|----------|--------|-----------|
| **Batch** | `_batch_convert()` → `handler.read()` → `convert_annotations()` → `handler.write()` | COCO target (single JSON) |
| **Streaming** | `stream_convert()` → `handler.iter_images()` → `_convert_single_image()` → `handler.write_one()` | YOLO/LabelMe target (per-file) |

**Template method hierarchy:**
- `convert()`: Concrete in `BaseConverter` — auto-dispatches: COCO target → `_batch_convert()`, else → `stream_convert()`. Subclasses should NOT override.
- `_batch_convert()`: Concrete template method in `BaseConverter` — orchestrates read → `convert_annotations()` → write with try/finally state cleanup. Subclasses should NOT override.
- `_convert_single_image(image_ann, **kwargs)`: Abstract — per-image coordinate transform (single source of truth). Uses shared utilities from `convert/utils.py`. COCO-source directions (COCO→YOLO, COCO→LabelMe) also rewrite `image_id` to the `file_name` basename stem so per-file output names match the image file stem (see `coco_file_name_to_image_id()`).
- `convert_annotations(source_annotations, kwargs)`: Abstract — batch coordinate transform. Base implementation raises `NotImplementedError` (no safe pass-through). Canonical delegation: calls `_convert_single_image()` per image.
- `stream_convert(source_path, target_path, **kwargs)`: Concrete template method in `BaseConverter` — streaming pipeline. Sets `self._source_path` for handlers that need it during `create_target_handler()`.
- `_ensure_categories_for_streaming()`: Pre-loads categories before streaming iteration. Base implementation checks `handler.categories`. COCO subclasses delegate to shared `ensure_coco_categories_for_streaming()` in `convert/utils.py`.
- `_post_batch_convert(result, source_handler, kwargs)`: Post-processing hook called after successful batch write. Base implementation adds RLE accuracy warnings when `do_rle=True` AND segmentation data exists (was previously duplicated in two subclasses). Subclasses may override for additional behavior.

**Shared coordinate transforms** (`convert/utils.py`):

| Function | Direction | Used By |
|----------|-----------|---------|
| `yolo_to_absolute_pixel(bbox, seg, w, h)` | YOLO normalized center → absolute px top-left | `YoloAndCocoConverter` (YOLO→COCO), `LabelMeAndYoloConverter` (YOLO→LabelMe) |
| `absolute_pixel_to_yolo(bbox, seg, w, h)` | Absolute px top-left → YOLO normalized center | `YoloAndCocoConverter` (COCO→YOLO), `LabelMeAndYoloConverter` (LabelMe→YOLO) |
| `read_coco_categories(json_path)` | Read COCO categories without full dataset load | `YoloAndCocoConverter`, `CocoAndLabelMeConverter` (_ensure_categories_for_streaming) |
| `coco_file_name_to_image_id(file_name, fallback_id)` | Derive per-file output `image_id` from COCO `file_name` stem (leading zeros kept, backslashes normalized, subdirs flattened, degenerate stems fall back) | `YoloAndCocoConverter` (COCO→YOLO), `CocoAndLabelMeConverter` (COCO→LabelMe) |

These are pure functions — stateless, no handler interaction. They replaced ~80 lines of duplicated coordinate math previously spread across two converter files.

- `YoloAndCocoConverter(source_to_target, prediction=False)`: YOLO ↔ COCO. `prediction=True` for model output. Supports `do_rle`.
  - YOLO→COCO: batch (COCO single JSON)
  - COCO→YOLO: streaming (per-file .txt)
- `LabelMeAndYoloConverter(source_to_target)`: LabelMe ↔ YOLO. Copies images between directories.
  - Both directions: streaming (per-file output)
- `CocoAndLabelMeConverter(source_to_target)`: COCO ↔ LabelMe.
  - COCO→LabelMe: streaming (per-file .json)
  - LabelMe→COCO: batch (COCO single JSON)

**State management**: `_source_annotations_for_target` stores categories for target handler creation. Must be cleared via `try/finally` in batch path. Streaming path avoids stale state by extracting categories upfront via `_ensure_categories_for_streaming()`.

**Log output** (`convert/log_templates.py`): Both `_batch_convert()` and `stream_convert()` call `format_convert_header()` at the start of each conversion and `format_convert_result()` at the end. The batch path includes duration in the write log message. `format_convert_result()` appends an output layout summary scanned from the actual target path (`format_output_layout()` — recursive file counts per directory, empty-dir hints; an empty `images/` notes that images are not copied).

### RLE Conversion (`dataflow/convert/rle_converter.py`)

Handles polygon-to-RLE and RLE-to-polygon conversion using pycocotools. **Critical**: RLE `counts` bytes must use `latin1` (not UTF-8) encoding for JSON serialization — latin1 provides lossless 1:1 byte-to-character mapping while UTF-8 crashes on arbitrary binary RLE data.

### Visualizers (`dataflow/visualize/`)

- `YOLOVisualizer(label_dir, image_dir, class_file, pose=False, kpts_config=None, **kwargs)`: YOLO annotation visualization (pose mode renders keypoints + skeleton)
- `LabelMeVisualizer(label_dir, image_dir, class_file=None, kpts_config=None, **kwargs)`: LabelMe annotation visualization (pose convention per gotcha #49)
- `COCOVisualizer(annotation_file, image_dir, **kwargs)`: COCO annotation visualization (skeleton comes from COCO categories)

All extend `BaseVisualizer` which provides `ColorManager` (HSV-based palette, max 1000 colors), image loading/drawing, and both display (`is_show`) and save (`is_save`) modes. Keypoints render as v=2 filled green / v=1 hollow orange circles plus class-color skeleton lines (config keys `kpt_*` / `skeleton_thickness`); the skeleton source is `kpts_config` (YOLO/LabelMe) or `handler.categories_meta` (COCO, handler stored on `self._handler` during `visualize()`).

**Two pipelines**, auto-selected by `BaseVisualizer.visualize()` based on `is_show`:

| Pipeline | Method | When Used |
|----------|--------|-----------|
| **Interactive** | Buffered while-loop → `handler.iter_images()` on demand → `_visualize_single_image()` → key dispatch | `is_show=True` (display window) |
| **Batch** | Streaming for-loop → `handler.iter_images()` → `_visualize_single_image()` → save | `is_show=False` (headless/save-only) |

**Interactive pipeline** (bidirectional navigation):
```
visualize()
├── handler = _create_handler()
├── image_iter = handler.iter_images()
├── Prime buffer with first image (next(image_iter) → RenderData)
├── Navigation loop:
│   ├── render_data = buffer[current_idx]          ← reuse cached RenderData
│   ├── _visualize_single_image(image_path, render_data)
│   │   ├── Load image, draw annotations, display/save
│   │   └── cv2.waitKeyEx(0) → return "next" | "prev" | "hint" | "snapshot" | "quit" | None
│   └── Dispatch: "next" → advance (fetch from iter if needed)
│                 "prev" → current_idx -= 1 (no-op at first)
│                 "hint" → re-log keyboard controls (stay on current image)
│                 "snapshot" → save to ./visualized_snapshots/ (stay on current image)
│                 "quit" → stop
│                 None   → skip (image load failure)
```

**Batch pipeline** (forward-only streaming, no display):

```
visualize()
├── handler = _create_handler()
├── for image_ann in handler.iter_images():
│   ├── render_data = _convert_to_render_data(image_ann)  ← per-image coordinate conversion
│   └── _visualize_single_image(image_path, render_data)   ← render + save (no waitKey)
```

**Template method hierarchy:**
- `_create_handler()`: Abstract — creates format-specific Label handler (lazy, not in `__init__`)
- `_convert_to_render_data(image_ann)`: Abstract — converts single ImageAnnotation (format-native coords) to RenderData (absolute pixel coords)
- `_visualize_single_image(image_path, render_data)`: Concrete — load image, draw annotations, display/save. Returns `"next"` (advance), `"prev"` (go back), `"hint"` (re-display hints), `"snapshot"` (save current image), `"quit"` (q/ESC), or `None` (load failure).

**Display behavior**: Uses a single persistent OpenCV window named `"DataFlow-CV Visualization"` (created once, reused across images) with fixed position. The window auto-sizes to match each image's dimensions, capped at 1920×1080. Title bar shows `[N/T] filename.jpg` for navigation context. Keyboard controls: `←`/`↑` for previous image (no-op at first), `→`/`↓`/`Enter`/`Space` for next image (no-op at last when iterator exhausted), `s` to save snapshot, `h` to re-display hints, `q`/`ESC` to exit. The window manager close button (X) may not work reliably — always use keyboard to close.

### Evaluators (`dataflow/evaluate/`)

Evaluation of object detection, instance segmentation, and pose (keypoint) results, wrapping pycocotools' `COCOeval`.

- `DetectionEvaluator(log_config=None)`: Detection evaluation using bbox IoU (`iouType='bbox'`). Input: GT COCO JSON + DT COCO JSON (with `score` field).
- `SegmentationEvaluator(log_config=None)`: Segmentation evaluation using mask IoU (`iouType='segm'`). Input: GT COCO JSON + DT COCO JSON (with `segmentation` and `score` fields).
- `KeypointEvaluator(log_config=None, sigmas=None)`: Pose evaluation using OKS (`iouType='keypoints'`). Input: GT/DT with `keypoints` + `score`. Sigmas resolve: explicit → COCO 17-keypoint official (k=17) → uniform 0.05 + WARNING. **The keypoint protocol yields 10 stats** (no small scale, maxDets=20) — `EvaluationMetrics.ar_max_20` carries the AR; `ap_small`/`ar_small`/`ar_max_1/10/100` stay -1.0 (see `spec_evaluate.md` §2.1).
- `compute_pr_f1(gt, dt, iou_threshold, confidence_threshold, iou_type, method, kpt_sigmas)`: Single-threshold P/R/F1 using manual greedy matching. Supports macro (default) and micro averaging for overall P/R/F1. Supports bbox IoU, mask IoU (via pycocotools `mask` module), and OKS (`iou_type='keypoints'` — the threshold is the OKS threshold). Independent of full COCOeval pipeline for speed.
- `EvaluationResult`: Structured container with 12 COCO metrics (+`ar_max_20`), per-class breakdown (verbose mode), and stats.

**Key data models**: `EvaluationMetrics` (12 standard metrics + `ar_max_20`), `PerClassMetrics` (per-category TP/FP/FN/AP/P/R/F1), `PRF1Result` (single-threshold P/R/F1).

**Verbose mode**: When `log_config.verbose=True`, computes per-class metrics and outputs a per-class breakdown table. Uses `LogManager` for file logging (same pattern as Convert and Visualize).

**DT input formats**: Accepts `str/Path` (COCO JSON file — full dict or plain list), `list` (in-memory annotation dicts), `dict` (COCO dict), or `DatasetAnnotations` (Label module). List-format DT is loaded via `coco_gt.loadRes()`, which copies images and categories from GT. GT input always requires a full COCO dict.

**pycocotools dependency**: pycocotools is a required runtime dependency for evaluation. Guard with `try/except ImportError` and raise a clear error message if not installed.

### Prediction File Conversion

YOLO prediction files (model output) differ from YOLO label files (ground truth):

| Format | Detection | Segmentation | Pose (Keypoints) | Token Count |
|--------|-----------|-------------|------------------|-------------|
| **Label** (GT) | `class_id cx cy w h` | `class_id x1 y1 ... xn yn` | `class_id cx cy w h px1 py1 pv1 ...` (5+3k) | Odd (>0) / 5+3k |
| **Prediction** (DT) | `class_id cx cy w h confidence` | `class_id x1 y1 ... xn yn confidence` | `class_id cx cy w h px1 py1 pv1 ... confidence` (6+3k) | Even (>0) / 6+3k |

Pose mode is explicit (`pose=True` / `--pose`) — token-count auto-detection is ambiguous (see gotcha #47).

Use `yolo2coco --prediction` to convert prediction files. **Output format**: plain JSON list of annotation dicts (Variant B per `spec_coco_format.md` §9.1) — each entry contains `image_id`, `category_id`, `bbox`, `area`, `score`, and optionally `segmentation`. The list format matches standard model inference output (Detectron2, MMDetection) and is loaded by pycocotools' `loadRes()`. For segmentation predictions, polygon format is used by default (pycocotools handles polygon→RLE internally during evaluation).

COCO prediction files exist in **two variants** (see `spec_coco_format.md` §9):
- **Variant A**: Full COCO dict (`images`, `annotations`, `categories`) — produced by `yolo2coco` (label/annotation mode)
- **Variant B**: Plain JSON list of annotation dicts — produced by `yolo2coco --prediction` (prediction mode), also the most common output from model inference frameworks

### CLI Structure (`dataflow/cli/`)

- `main.py`: Entry point `cli` group with global `--version`/`-v` flag
- `commands/convert.py`: 6 subcommands — `yolo2coco`, `yolo2labelme`, `labelme2yolo`, `labelme2coco`, `coco2yolo`, `coco2labelme`. `yolo2coco` supports `--prediction` for model output.
- `commands/visualize.py`: 3 subcommands — `yolo`, `labelme`, `coco`
- `commands/evaluate.py`: 3 subcommands — `detection`, `segmentation`, `keypoints`. All support `--prf1` (P/R/F1 only — skips COCOeval, mutually exclusive with mAP), `--prf1-iou`, `--prf1-conf`, and `--prf1-method` (macro|micro) options.
- `commands/utils.py`: Shared decorators (`add_common_options`), validators, and `FormattedCommand` (custom Click Command with aligned argument display in --help). `add_visualize_options` lives in `commands/visualize.py`.
- `exceptions.py`: Exception hierarchy with distinct exit codes:
  - `InputError` (exit 2), `RuntimeCLIError` (exit 4)
  - All extend `click.ClickException` for clean CLI error display

Common CLI options: `--verbose` (enable file logging), `--log-dir` (log output directory, default `./logs/`), `--no-strict` (disable strict mode; available for convert and visualize only — analyse is always non-strict), `--display/--no-display` (control visualization window for visualize).

### Utilities (`dataflow/util/`)

- `logging.py`: Unified `LogManager(LogConfig)` replaces the old `LoggingOperations` + `VerboseLoggingOperations` classes. `LogConfig` is a frozen dataclass with `name`, `verbose`, `log_dir` fields. `LogManager` provides `logger` (console + optional file handler), `log_path`, and `child(suffix)` for sub-components. Also provides format helpers (`format_divider`, `format_section`, `format_kv`, `format_result_block`, `format_table`) and `detect_image_error()`.
- File I/O is handled directly with `pathlib.Path` methods — the old `FileOperations` wrapper class was removed.

## Critical Implementation Details

### Coordinate Systems

**Native format storage:** Each handler stores coordinates in its format's native representation. There is no unified normalized internal model.

| Format | Bbox origin | Coordinate space | Validated by |
|--------|------------|-----------------|-------------|
| YOLO | Center | Normalized (0-1) | `_validate_normalized_coordinate()` |
| LabelMe | Top-left | Absolute pixels | `_validate_absolute_coordinate()` |
| COCO | Top-left | Absolute pixels | `_validate_absolute_coordinate()` |

**Coordinate transforms** happen exclusively in converters (`dataflow/convert/`), not in handlers or visualizers. The single source of truth is `_convert_single_image()`, which delegates to shared utilities in `convert/utils.py` (`yolo_to_absolute_pixel()` / `absolute_pixel_to_yolo()`). The batch `convert_annotations()` delegates to `_convert_single_image()` in a loop. Visualizers do per-image coordinate conversion to `RenderData` in `_convert_to_render_data()` (format-native → absolute pixels for OpenCV drawing).

> **Related gotchas**: [Coordinate Systems](#coordinate-systems-1), [Cross-Format Conversion](#cross-format-conversion)

### RLE Serialization

pycocotools `mask.encode()` returns binary `counts` bytes. For JSON serialization:
- **Write path** (`coco_handler.py`, `rle_converter.py`): `counts_bytes.decode("latin1")` → string for JSON
- **Read path** (`coco_handler.py`): `counts_str.encode("latin1")` → bytes for `mask.decode()`

Never use UTF-8 for RLE counts — it cannot represent all 256 byte values and will cause `UnicodeDecodeError` crashes.

> **Related gotchas**: [RLE & Encoding](#rle--encoding)

### Visualizer Rendering Pipeline

Visualizers convert annotations per-image to `RenderAnnotation` (absolute pixel integers) during `_convert_to_render_data()`. Drawing methods receive pre-computed absolute pixel coordinates — no coordinate math happens in the draw path. The first image appears as soon as the first annotation file is parsed (primed into the buffer in interactive mode; streamed in batch mode).

**Pose rendering**: `RenderAnnotation.keypoints` (abs-px `(x, y, v)` triplets) + `skeleton` (edge index pairs) draw after bbox/polygon/RLE and before the label. Skeleton edges with an out-of-range index are skipped silently. When bbox is absent, it falls back to the labeled (v>0) keypoint extent (same rule as the polygon fallback). Contract: `spec_visualize.md` §4.3.

> **Related gotchas**: [Visualizer Behavior](#visualizer-behavior)

### Validation Behavior

- **Strict mode** (default): Validation errors immediately raise exceptions / return error results.
- **Non-strict mode**: Errors are collected as warnings; processing continues where possible. CLI now supports `--no-strict`.
- **Image errors**: Missing/unreadable images are always treated as warnings regardless of strict mode. **Exception — LabelMe**: When JSON contains valid `imageWidth`/`imageHeight`, the image file is not required and its absence produces no warning (dimensions are read from JSON).
- **Coordinate validation**: Format-aware — YOLO coords checked in [0,1]; LabelMe/COCO coords are **clamped to image boundaries before validation** (`_clamp_abs_bbox()` / `_clamp_abs_points()` in base handler). Clamping emits a WARNING but is independent of strict_mode — it is data normalization, not error handling. Only non-finite values or zero-area bboxes after clamping are rejected.

> **Related gotchas**: [Coordinate Systems](#coordinate-systems-1), [Analyse Module](#analyse-module)

## Development Commands

| Command | What It Does |
|---------|-------------|
| `pytest` | Run full test suite |
| `pytest -x -q` | Stop on first failure, quiet |
| `ruff check dataflow tests samples` | Lint |
| `ruff format --check dataflow tests samples` | Format check |
| `mypy dataflow` | Type check |

Run all three: `pytest -q && ruff check dataflow tests samples && ruff format --check dataflow tests samples && mypy dataflow`

### Installation

```bash
pip install -e .                    # Editable install (recommended for dev)
pip install -e .[dev]               # With test/lint deps
pip install -e .[coco]              # With pycocotools for RLE support
```

With editable install, use `python -m dataflow.cli` instead of `dataflow-cv`.

### Manual CLI Verification

```bash
# Test conversion (label)
dataflow-cv convert yolo2coco --verbose images/ yolo_labels/ classes.txt /tmp/out.json

# Test conversion (prediction)
dataflow-cv convert yolo2coco --prediction --verbose images/ yolo_labels/ classes.txt /tmp/pred.json

# Test visualization (non-display)
dataflow-cv visualize yolo --no-display --verbose images/ yolo_labels/ classes.txt --save /tmp/viz/

# Test evaluation
dataflow-cv evaluate detection --verbose --prf1 assets/test_data/evaluate/gt_coco.json assets/test_data/evaluate/dt_coco.json
```

### Test Structure

```
tests/
├── conftest.py      # Shared fixtures (project_root, test_data_dir, etc.)
├── label/           # Handler unit tests (read/write/validate per format)
├── convert/         # Converter unit tests + integration tests
├── visualize/       # Visualizer unit tests
├── evaluate/        # Evaluator unit tests + metric computation tests
├── util/            # Utility unit tests (LogManager, format helpers)
└── cli/             # CLI tests (convert, visualize, evaluate, analyse)
```

Test data lives in `assets/test_data/`, organized by format (det/seg) and annotation type. Evaluate test data lives under `assets/test_data/evaluate/`.

## Known Gotchas

> Categorized by topic and severity. **[!]** = critical (causes silent bugs or crashes if missed). **[*]** = important (affects correctness or design decisions). No marker = reference (behavioral context).

### [!] Coordinate Systems

1. **BoundingBox semantics depend on format**: The same `BoundingBox` class is used for all formats. Always check `DatasetAnnotations.format` to interpret `(x, y, width, height)` correctly. See [Coordinate Systems](#coordinate-systems) for the authoritative table.
2. **Shared coordinate transforms are in `convert/utils.py`**: `yolo_to_absolute_pixel()` and `absolute_pixel_to_yolo()` are the canonical implementations. New YOLO-involving converters must use these, not reimplement the math.
3. **Coordinate clamping**: All handlers clamp out-of-bounds coordinates before validation:
   - **YOLO**: Bbox edges and polygon points clamped to `[0, 1]` via `_clamp_normalized_bbox()` / `_clamp_normalized_points()`. Change detection threshold is `1e-6` — sub-threshold changes are silent (suppresses string↔float round-trip noise).
   - **LabelMe / COCO**: Bbox and polygon points clamped to `[0, width] × [0, height]` via `_clamp_abs_bbox()` / `_clamp_abs_points()`. Change detection threshold is `1e-9`.
   Clamping emits a WARNING only when the change exceeds the threshold, and is independent of `strict_mode` — it is data normalization, not error handling. Only non-finite values or zero-area bboxes after clamping are rejected during validation.

### [!] RLE & Encoding

4. **RLE encoding**: Always `latin1`, never `utf-8`, for byte↔string round-trips. UTF-8 cannot represent all 256 byte values and will crash on arbitrary binary RLE data.
5. **RLE warning is conditional**: Only added when `do_rle=True` AND the source dataset actually contains segmentation data (`handler.is_seg`). Detection-only datasets with `--do-rle` no longer produce misleading warnings.

### [!] Architecture Constraints

6. **`convert_annotations()` must be overridden**: The base class raises `NotImplementedError` — there is no safe pass-through default. Every concrete converter must explicitly implement coordinate transformation.
7. **`write_one()` is part of the handler contract**: `BaseAnnotationHandler` declares it as abstract. COCO handler raises `NotImplementedError`; YOLO/LabelMe handlers write per-file. New handlers must implement it.
8. **`_log_error` is inline per base class**: Each base class implements its own `_log_error()` directly (no shared utility). Label: ERROR + raise in strict mode. Convert: ERROR + raise in strict mode. Visualize: ERROR (never raises — read-only). Evaluate: ERROR + always raise.

### [!] Cross-Format Conversion

9. **COCO↔YOLO precision loss**: Cross-format conversion between normalized (YOLO) and absolute pixel (LabelMe/COCO) is inherently lossy (±1 px). See `spec_conversion.md` for details.
45. **[!] Multi-segment COCO polygons merge at read time**: `CocoAnnotationHandler` reduces multi-segment `segmentation: [[...], [...]]` (and all RLE contours) to **one merged outline** via `merge_polygon_segments()` in `label/utils.py` — nearest-point chaining with doubled-back bridges, consecutive-dup removal, single-ring identity (bit-identical). A flat concatenation fabricates mask area between disjoint segments, so never revert to append-only. Rasterizing the merged outline reproduces the source union; the only artifact is a ~1-px band along the connecting bridge. Contract: `spec_label.md` §4.2 / `spec_conversion.md` §9.4.

### [*] Converter Implementation

10. **Converter state**: `_source_annotations_for_target` must be cleared in a `finally` block to prevent stale state on exceptions.
11. **COCO image id resolution**: Digit-string `image_id` → its `int` value; non-digit → dedicated counter ids that skip digit-reserved values; colliding ids (e.g. `"01"` vs `"1"`) get fresh counter ids so `images[].id` stays unique. Canonical implementation: `resolve_coco_image_ids()` in `dataflow/label/utils.py` — used by both `CocoAnnotationHandler._prepare_coco_data()` and `evaluate/utils.py::_dataset_to_coco_dict()`. Never emit string image ids into COCO JSON.
12. **`BaseConverter._post_batch_convert()` handles RLE warnings**: The base class implementation includes RLE accuracy warning logic (previously duplicated in two subclasses). Subclasses should call `super()._post_batch_convert(result, source_handler, kwargs)` if extending.
13. **COCO categories pre-loading is shared**: `ensure_coco_categories_for_streaming()` in `convert/utils.py` is the canonical implementation. Both `YoloAndCocoConverter` and `CocoAndLabelMeConverter` delegate to it.
14. **`_source_path` declared in `BaseConverter.__init__`**: Set to `None` at init time; assigned the actual path during streaming. Declaration makes it visible to static analysis.
15. **[!] COCO→per-file outputs are named by `file_name` stem, not COCO `id`**: `coco2yolo` / `coco2labelme` rewrite `image_id` to the basename stem of the COCO `file_name` via `coco_file_name_to_image_id()` (leading zeros preserved, backslashes normalized, subdirectories flattened, empty `file_name` falls back to the numeric id). `stream_convert()` warns on renames and duplicate output stems. The COCO handler itself still exposes `image_id` as the numeric id string — `evaluate/utils.py` `_dataset_to_coco_dict()` and the COCO write path depend on that, so never change the handler's image_id semantics. `image_path` keeps the full relative `file_name` (not flattened).
46. **[!] COCO→YOLO / COCO→LabelMe skip `iscrowd=1` by default**: crowd annotations are filtered in `_convert_single_image()` (converter layer, not the handler — evaluation and visualization keep their crowd semantics). `save_crowd=True` (CLI: `--save-crowd`) writes them as ordinary rows/shapes, and each skipped image logs one WARNING with the count. Converted-object counts exclude skipped crowds. Contract: `spec_conversion.md` §7.1.

### [!] Pose & Keypoints

47. **[!] YOLO pose mode is explicit — never auto-detect by token count**: A pose row has 5+3k (label) / 6+3k (prediction) tokens; whenever 3k is even (k even) the length collides with a segmentation row and is silently misparsed (11 tokens = 2-keypoint pose OR 5-point segmentation; an 18-keypoint row parses as a 29-point segmentation); whenever 3k is odd (k odd) the length is invalid in det/seg mode and is rejected (a 17-keypoint row has 56 tokens, even). `pose=True` (handler param, CLI `--pose` in P3) selects the interpretation. Within a dataset k is fixed — the first valid row sets it, mismatches are errors (strict) / skipped with WARNING (non-strict). Contracts: `spec_yolo_format.md` §2.3 / `spec_label.md` §4.1.
48. **[!] Pose conversion is opt-in via `pose=True` (CLI `--pose`)** (v3.4.0): pose mode converts keypoints — objects without keypoints are skipped, segmentation is dropped for YOLO targets (pose rows cannot carry it), and k consistency is enforced converter-level (`enforce_pose_k()`: first object sets `_pose_k`, mismatch = strict error / non-strict skip). Non-pose mode **drops keypoints** with one WARNING per image and converts bbox/seg as usual. `--kpts-config` feeds names/skeleton into COCO categories (placeholders when absent); `--save-kpts-config` writes a definition-YAML sidecar from COCO categories on `coco2yolo`/`coco2labelme`, **filtering out-of-range skeleton edges** (the official COCO person skeleton contains index 17 for a 17-keypoint list — the strict loader rejects it). Contract: `spec_conversion.md` §3.7 / `spec_convert.md` §2.1.3.
49. **[!] LabelMe pose requires a rectangle per group**: One pose instance = `point` shapes (keypoint-name labels) + one `rectangle` (class + bbox) sharing a `group_id`. The rectangle is **required** — keypoint labels carry no class information, so a point group without one is a parse error. A `point` without a `group_id` is a parse error (unchanged). Point labels never enter `categories` (they are keypoint names, not classes). v=1 visibility (labeled but not visible) round-trips via the point shape's `difficult` flag (read: `difficult` → v=1; write: v=1 → `difficult=True`) — before v4.0.0 v=1 was silently lost. Contract: `spec_labelme_format.md` §3.4/§3.5.
50. **[!] COCO pose metadata round-trips via `categories_meta`**: Category `keypoints` (names) / `skeleton` (edges) are stored in `dataset_info["categories_meta"]` on read and merged back into `categories` on write (`_prepare_coco_data` excludes the key from the extras passthrough). Source `num_keypoints` is **ignored on read** — recomputed via `Keypoints.count_labeled()` on write. kpts YAML configs (superset of X-AnyLabeling `yolov8_pose.yaml`: `keypoints` global list, per-class `classes`, optional `skeleton`/`sigmas`) load via `load_kpts_config()` in `label/utils.py`. Contracts: `spec_label.md` §4.2/§4.4.

### [*] COCO & Evaluation
16. **DT predictions require `score`**: COCO prediction JSON must include `"score"` in every annotation. Missing scores cause errors in strict mode.
17. **DT predictions require `area`**: pycocotools `COCOeval` requires `area` on both GT and DT. Populate as `bbox.width * bbox.height`.
18. **Segmentation evaluation with mask IoU**: pycocotools automatically converts polygon → RLE internally during `COCOeval.evaluate()`. Pre-converting to RLE is unnecessary — polygon format is recommended.
19. **COCO prediction file formats**: Two variants — Variant A (full COCO dict, from `yolo2coco`), Variant B (plain JSON list, from `yolo2coco --prediction`, Detectron2, MMDetection). Evaluate accepts both via `_load_dt()`. See `spec_coco_format.md` §9.
20. **`CocoAnnotationHandler.prediction` parameter**: `True` → list format (Variant B). `False` → full COCO dict (Variant A). Propagated via `YoloAndCocoConverter(prediction=True)` → `create_target_handler()` → `CocoAnnotationHandler`.
21. **Prediction `score` field in list format**: Always included (not gated by `confidence < 1.0`). No `id` field — pycocotools `loadRes()` auto-assigns IDs.
22. **Prediction conversion is `yolo2coco` only**: Only `yolo2coco` supports `--prediction`. LabelMe has no structural label vs prediction distinction. Non-YOLO predictions are typically already in COCO list format.
23. **P/R/F1 macro vs micro averaging**: `method="macro"` (default) = mean of per-class values (equal weight). `method="micro"` = summed TP/FP/FN across all categories (weighted by annotation count). Per-class results identical in both modes.
24. **Mask IoU for segmentation PRF1**: `compute_pr_f1(iou_type='segm')` uses pycocotools `mask` module. Both polygon and RLE input supported. Image dimensions from `coco_gt.loadImgs()`. Crowd annotations handled via `mask.iou()`'s `iscrowd` parameter.
25. **`--prf1` skips mAP**: The `--prf1` CLI flag computes P/R/F1 only — COCOeval is not invoked. mAP and P/R/F1 are mutually exclusive. Run twice to get both.
26. **COCO handler derives bbox from polygon for seg-only objects**: When `segmentation` exists without `bbox`, `_object_to_coco_annotation()` computes bbox from polygon extent. Previously left `bbox` as `[]`, violating COCO format requirements (`spec_coco_format.md` §4).
27. **Evaluate segm validation aborts on missing data**: `_validate_segm_data()` returns errors, not warnings. When `iouType='segm'` and GT/DT lacks segmentation, evaluation aborts — mask-based metrics on bbox data would be misleading.

### [*] YOLO Format

28. **YOLO prediction format**: 6 tokens for detection, even tokens for segmentation, vs 5/odd for labels. Use `--prediction` with `yolo2coco`. Mixed label/prediction files not supported.
29. **YOLO confidence validation rejects NaN**: `YoloAnnotationHandler` uses `math.isfinite()` alongside `[0, 1]` range check. `float('nan')` passes a range-only check silently — the `isfinite()` guard catches NaN, Inf, and -Inf.
30. **YOLO class_id may be float-formatted**: Some tooling writes ``5.000000`` instead of ``5``. `YoloAnnotationHandler._parse_class_id()` handles this, but code parsing YOLO `.txt` directly must also handle it. Use `parse_yolo_class_id()` from `dataflow/label/utils.py` — `int(token)` on float strings raises `ValueError`.
31. **[!] YOLO write row priority — pose wins over segmentation, which wins over bbox**: In `_object_to_yolo_line()`, the keypoints branch (pose mode) must be checked **first**, then segmentation, then bbox. COCO annotations always carry a `bbox` field, so bbox-first ordering silently drops polygon/RLE segmentation and pose keypoints from COCO→YOLO conversions (writes 5-token rows). Empty `Segmentation.points` falls back to the bbox row. In pose mode, segmentation is dropped with a WARNING (pose rows cannot carry it); in det/seg mode, objects with keypoints are skipped with a WARNING. Contract: `spec_label.md` §4.1.

### [*] Logging

32. **`LogConfig` is the single entry point**: All modules accept `log_config: Optional[LogConfig] = None`. `LogConfig` is a frozen dataclass with `name`, `verbose`, `log_dir`. The old `LoggingOperations`, `VerboseLoggingOperations`, and `FileOperations` classes have been removed.

### Visualizer Behavior

33. **Progress bar edge case**: Guard against `filled == width` causing `"." * -1`. Batch-mode progress bars only — interactive mode uses window title bar.
34. **Visualization keyboard control**: OpenCV window captures input via `cv2.waitKeyEx(0)`. Arrow keys (`←/↑` prev, `→/↓` next), `s` = snapshot, `h` = hints, `Enter`/`Space` = advance, `q`/`ESC` = exit. Window manager close button (X) may not work — always use keyboard.
35. **Single persistent window**: One window (`"DataFlow-CV Visualization"`), reused for all images. Title bar: `[N/T] filename.jpg`. Auto-sizes to image dimensions, fixed position.
36. **`RenderData` has no width/height fields**: Only holds `annotations: List[RenderAnnotation]`. Image dimensions read from `image.shape` at draw time. Do not add `image_width`/`image_height` — redundant.

### Analyse Module

37. **Format auto-detection**: `detect_format()` inspects the label path — single `.json` → COCO, directory of only `.txt` → YOLO, directory of `.json` (first checked: `"shapes"` → LabelMe, `"images"` → COCO). Mixed extensions or empty directories raise `ValueError`.
38. **Analyse is read-only**: All operations run handlers with `strict_mode=False` — errors accumulated in `AnalysisResult.errors`, never raised. Differs from Convert (raises in strict mode) and Evaluate (always raises).
39. **`--no-strict` unavailable for analyse**: Analyse is always non-strict. `--no-strict` only available on `convert` and `visualize` subcommands.

### Misc

40. **LabelMe imageData**: Not required on read; valid external files may omit it.
41. **Evaluate `validate_inputs` raises with all errors**: All validation errors collected and raised together via `ValueError("\n".join(errors))`. `evaluate()` catches this and splits into individual `result.errors` entries — all problems visible in log and programmatic output.
42. **Deleted exception classes**: `ParameterError`, `OutputError`, `SystemError` no longer exist. Use `InputError` (exit 2) and `RuntimeCLIError` (exit 4).
43. **Auto-generated class files cleaned up at exit**: `_auto_generate_class_file()` registers temp `classes.txt` for cleanup via `atexit`. Do not add manual cleanup in callers.
44. **dataflow-cv skill version sync after release**: after each release that changes the CLI/API surface, sync the pinned version in the Step 0 gate of `plugins/dataflow/skills/dataflow-cv/SKILL.md` (claude-skills repo — the skill pins major.minor, patch tolerated; bump `plugins/dataflow/.claude-plugin/plugin.json` to match), and mirror any API changes into `docs/en/api.md` + `docs/zh/api.md` (both are user-facing API references that must stay current); the public-surface definition lives in the Public Surface section, the rebase procedure in the Specifications section.
