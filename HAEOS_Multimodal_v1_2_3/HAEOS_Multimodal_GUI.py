#!/usr/bin/env python3
from __future__ import annotations

import json
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import subprocess
import sys
import threading
import time
import tkinter as tk
from copy import deepcopy
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

import pandas as pd

from Module_Multimodal_Config import (
    DEFAULT_CONFIG,
    load_feature_set_file,
    load_project,
    resolve_experiment,
    resolve_output_root,
    save_feature_set_file,
    save_project,
    slug,
    stable_hash,
    validate_project,
    convert_project_paths_for_wsl,
    windows_path_to_wsl,
)
from Module_Multimodal_Data import build_cohort, load_targets_file
from Module_Multimodal_Reporting import aggregate_experiment_outputs

SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER = SCRIPT_DIR / "Module_Multimodal_Runner.py"
DEFAULT_EXPERIMENTS_ROOT = SCRIPT_DIR.parent

# The H5 feature store can remain in WSL even when the GUI is run natively on
# Windows. Users can override this default in Tab 1 or with the environment
# variable HAEOS_PREPROCESSING_ROOT.
PREFERRED_WSL_PREPROCESSING_ROOT = Path(
    r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.experiments\.preprocessing"
)
DEFAULT_PREPROCESSING_ROOT = Path(
    os.environ.get("HAEOS_PREPROCESSING_ROOT", str(PREFERRED_WSL_PREPROCESSING_ROOT))
)

DEFAULT_CLINICAL_TABLE = SCRIPT_DIR / "clinical_for_stamp.csv"
DEFAULT_SLIDE_TABLE = SCRIPT_DIR / "slides_for_stamp.csv"

# Clinical feature sets are tiny lists, not the H5 feature matrices. A local
# bundle beside the GUI is preferred, with the older WSL bundle as a fallback.
LOCAL_FEATURE_SET_FILE = SCRIPT_DIR / "Feature_Sets.txt"
PREFERRED_WSL_FEATURE_SET_FILE = Path(
    r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.experiments\HAEOS_Multimodal_v1\Feature_Sets\Feature_Sets.txt"
)
DEFAULT_FEATURE_SET_FILE = Path(
    os.environ.get(
        "HAEOS_FEATURE_SET_FILE",
        str(LOCAL_FEATURE_SET_FILE if LOCAL_FEATURE_SET_FILE.exists() else PREFERRED_WSL_FEATURE_SET_FILE),
    )
)


def _has_h5(path: Path, *, exclude_slide_encodings: bool = False) -> bool:
    try:
        if not path.exists() or not path.is_dir():
            return False
        for item in path.rglob("*.h5"):
            if exclude_slide_encodings and ".slide_encodings" in item.parts:
                continue
            return True
    except OSError:
        return False
    return False


def discover_datasets(preprocessing_root: Path) -> list[str]:
    try:
        return sorted(
            [p.name for p in preprocessing_root.iterdir() if p.is_dir()],
            key=str.lower,
        )
    except OSError:
        return []


def tile_feature_dir(preprocessing_root: Path, dataset: str, extractor: str) -> Path:
    return preprocessing_root / dataset / extractor / extractor


def discover_extractors(preprocessing_root: Path, dataset: str, level: str = "tile") -> list[str]:
    root = preprocessing_root / str(dataset or "")
    available: list[str] = []
    try:
        for child in root.iterdir():
            if not child.is_dir():
                continue
            physical = child / child.name
            has_tile = _has_h5(physical, exclude_slide_encodings=True)
            has_slide = _has_h5(physical / ".slide_encodings")
            if (level == "slide" and has_slide) or (level != "slide" and has_tile):
                available.append(child.name)
    except OSError:
        pass
    return sorted(set(available), key=str.lower)


def discover_slide_encodings(tile_dir: Path) -> list[tuple[str, Path]]:
    root = tile_dir / ".slide_encodings"
    found: dict[str, Path] = {}
    try:
        for h5_path in root.rglob("*.h5"):
            parent = h5_path.parent
            try:
                label = " / ".join(parent.relative_to(root).parts)
            except ValueError:
                label = parent.name
            found[label] = parent
    except OSError:
        pass
    return sorted(found.items(), key=lambda item: item[0].lower())


class HAEOSMultimodalGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HAEOS Multimodal Experiment Builder")
        self.root.geometry("1420x900")
        self.root.minsize(1180, 760)
        self.config: dict[str, Any] = deepcopy(DEFAULT_CONFIG)
        self._apply_script_defaults(self.config)
        self.project_path: Path | None = None
        self.clinical_columns: list[str] = []
        self.targets_registry: dict[str, Any] = {}
        self.runner_process: subprocess.Popen | None = None
        self.last_log_offsets: dict[Path, int] = {}

        self._build_variables()
        self._build_ui()
        self.refresh_dataset_choices()
        self.refresh_data_columns()
        self._autoload_feature_sets_if_empty()
        self._refresh_all()
        self.root.after(1000, self._poll_progress)

    @staticmethod
    def _apply_script_defaults(config: dict[str, Any]) -> None:
        datasets = discover_datasets(DEFAULT_PREPROCESSING_ROOT)
        preferred = "DLBCL-Morphology_v1_FINAL"
        dataset = preferred if preferred in datasets else (datasets[0] if datasets else "")
        config.setdefault("project", {})
        config.setdefault("data", {})
        config["project"].setdefault("name", "DLBCL_Multimodal_v1")
        if config["project"].get("name") in {"", "HAEOS_Multimodal_Project"}:
            config["project"]["name"] = "DLBCL_Multimodal_v1"
        config["project"]["execution_backend"] = config["project"].get("execution_backend") or "native"
        config["data"].setdefault("dataset", dataset)
        if not config["data"].get("dataset"):
            config["data"]["dataset"] = dataset
        # Preserve project-specific paths. Earlier builds overwrote the saved
        # preprocessing root every time a project was loaded.
        config["data"]["preprocessing_root"] = (
            config["data"].get("preprocessing_root") or str(DEFAULT_PREPROCESSING_ROOT)
        )
        config["data"]["clinical_table"] = config["data"].get("clinical_table") or str(DEFAULT_CLINICAL_TABLE)
        config["data"]["slide_table"] = config["data"].get("slide_table") or str(DEFAULT_SLIDE_TABLE)
        config["data"]["feature_set_file"] = (
            config["data"].get("feature_set_file") or str(DEFAULT_FEATURE_SET_FILE)
        )
        # The clinical table itself is the target registry source.
        config["data"]["targets_file"] = config["data"].get("targets_file") or config["data"]["clinical_table"]

    def _build_variables(self) -> None:
        self.project_name = tk.StringVar(value=self.config["project"]["name"])
        self.dataset = tk.StringVar(value=self.config["data"].get("dataset", ""))
        self.preprocessing_root = tk.StringVar(
            value=self.config["data"].get("preprocessing_root", str(DEFAULT_PREPROCESSING_ROOT))
        )
        self.clinical_table = tk.StringVar(value=self.config["data"].get("clinical_table", str(DEFAULT_CLINICAL_TABLE)))
        self.slide_table = tk.StringVar(value=self.config["data"].get("slide_table", str(DEFAULT_SLIDE_TABLE)))
        self.feature_set_file = tk.StringVar(
            value=self.config["data"].get("feature_set_file", str(DEFAULT_FEATURE_SET_FILE))
        )
        self.targets_file = tk.StringVar(value=self.config["data"].get("targets_file", str(DEFAULT_CLINICAL_TABLE)))
        self.clinical_pid_col = tk.StringVar(value="PATIENT")
        self.slide_pid_col = tk.StringVar(value="PATIENT")
        self.filename_col = tk.StringVar(value="FILENAME")
        self.require_all_slides = tk.BooleanVar(value=False)
        self.output_root = tk.StringVar(value=str(SCRIPT_DIR / ".multimodal_experiments"))
        self.execution_backend = tk.StringVar(value=self.config["project"].get("execution_backend", "native"))
        self.wsl_distro = tk.StringVar(value="Ubuntu-22.04")
        self.wsl_python = tk.StringVar(value="python3")

        self.n_splits = tk.IntVar(value=5)
        self.seed = tk.IntVar(value=42)
        self.max_epochs = tk.IntVar(value=100)
        self.patience = tk.IntVar(value=20)
        self.batch_size = tk.IntVar(value=16)
        self.bag_size = tk.IntVar(value=512)
        self.learning_rate = tk.StringVar(value="1e-4")
        self.weight_decay = tk.StringVar(value="1e-4")
        self.num_workers = tk.IntVar(value=0)
        self.mixed_precision = tk.BooleanVar(value=True)
        self.bootstrap_iterations = tk.IntVar(value=500)
        self.device = tk.StringVar(value="auto")

        self.source_id = tk.StringVar(value="")
        self.source_level = tk.StringVar(value="tile")
        self.source_extractor = tk.StringVar(value="")
        self.source_slide_encoding = tk.StringVar(value="")
        self.source_feature_dir = tk.StringVar(value="")
        self.source_aggregation = tk.StringVar(value="vit")
        self.slide_encoding_paths: dict[str, Path] = {}

        self.feature_set_id = tk.StringVar(value="")
        self.feature_set_target = tk.StringVar(value="")

        self.experiment_id = tk.StringVar(value="")
        self.experiment_target = tk.StringVar(value="")
        self.experiment_feature_set = tk.StringVar(value="")
        self.experiment_fusion = tk.StringVar(value="concat")
        self.experiment_positive_class = tk.StringVar(value="")
        self.include_controls = tk.BooleanVar(value=True)
        self.target_info_text = tk.StringVar(value="Choose a target to enumerate classes from the clinical table.")

        self.progress_text = tk.StringVar(value="Idle")
        self.current_text = tk.StringVar(value="No active run")
        self.project_progress_value = tk.DoubleVar(value=0)
        self.current_progress_value = tk.DoubleVar(value=0)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Treeview", rowheight=25)
        style.configure("Heading.TLabel", font=("Segoe UI", 12, "bold"))

        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="HAEOS Multimodal Experiment Builder", style="Heading.TLabel").pack(side="left")
        ttk.Label(
            top,
            text="Neural feature fusion only — no Random Forest, XGBoost, or tree modelling",
        ).pack(side="left", padx=18)
        ttk.Button(top, text="Save Project", command=self.save_project_dialog).pack(side="right", padx=4)
        ttk.Button(top, text="Load Project", command=self.load_project_dialog).pack(side="right", padx=4)
        ttk.Button(top, text="New", command=self.new_project).pack(side="right", padx=4)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.project_tab = ttk.Frame(notebook, padding=10)
        self.sources_tab = ttk.Frame(notebook, padding=10)
        self.features_tab = ttk.Frame(notebook, padding=10)
        self.experiments_tab = ttk.Frame(notebook, padding=10)
        self.run_tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.project_tab, text="1. Project & Hyperparameters")
        notebook.add(self.sources_tab, text="2. Image Sources")
        notebook.add(self.features_tab, text="3. Clinical Feature Sets")
        notebook.add(self.experiments_tab, text="4. Experiment Queue")
        notebook.add(self.run_tab, text="5. Run & Results")

        self._build_project_tab()
        self._build_sources_tab()
        self._build_features_tab()
        self._build_experiments_tab()
        self._build_run_tab()

    @staticmethod
    def _path_row(parent, row: int, label: str, variable: tk.StringVar, command) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(parent, text="Browse", command=command).grid(row=row, column=2, padx=4, pady=4)

    def _build_project_tab(self) -> None:
        self.project_tab.columnconfigure(0, weight=1)
        data_frame = ttk.LabelFrame(self.project_tab, text="Dataset and patient matching", padding=10)
        data_frame.grid(row=0, column=0, sticky="nsew")
        data_frame.columnconfigure(1, weight=1)

        ttk.Label(data_frame, text="Project name").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(data_frame, textvariable=self.project_name).grid(row=0, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(data_frame, text="STAMP dataset").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        dataset_row = ttk.Frame(data_frame)
        dataset_row.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        dataset_row.columnconfigure(0, weight=1)
        self.dataset_combo = ttk.Combobox(dataset_row, textvariable=self.dataset, state="readonly")
        self.dataset_combo.grid(row=0, column=0, sticky="ew")
        self.dataset_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dataset_changed())
        ttk.Button(dataset_row, text="Rescan", command=self.refresh_dataset_choices).grid(row=0, column=1, padx=(6, 0))

        ttk.Label(data_frame, text="Preprocessing / H5 feature root").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        preprocessing_row = ttk.Frame(data_frame)
        preprocessing_row.grid(row=2, column=1, sticky="ew", padx=4, pady=4)
        preprocessing_row.columnconfigure(0, weight=1)
        ttk.Entry(preprocessing_row, textvariable=self.preprocessing_root).grid(row=0, column=0, sticky="ew")
        ttk.Button(preprocessing_row, text="Browse", command=self._browse_preprocessing_root).grid(row=0, column=1, padx=(6, 0))
        ttk.Button(preprocessing_row, text="Rescan", command=self.refresh_dataset_choices).grid(row=0, column=2, padx=(6, 0))

        self._path_row(data_frame, 3, "Clinical table", self.clinical_table, self._browse_clinical)
        self._path_row(data_frame, 4, "Slide table", self.slide_table, self._browse_slide_table)
        self._path_row(
            data_frame, 5, "Clinical feature-set bundle", self.feature_set_file, self._browse_feature_set_bundle
        )
        ttk.Label(data_frame, text="Target source").grid(row=6, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(data_frame, textvariable=self.targets_file, state="readonly").grid(row=6, column=1, sticky="ew", padx=4, pady=4)
        ttk.Label(
            data_frame,
            text="Targets are enumerated directly from clinical_for_stamp.csv; feature-set lists are embedded in saved projects.",
        ).grid(row=7, column=1, sticky="w", padx=4, pady=(0, 6))

        ttk.Label(data_frame, text="Clinical patient ID column").grid(row=8, column=0, sticky="w", padx=4, pady=4)
        self.clinical_pid_combo = ttk.Combobox(data_frame, textvariable=self.clinical_pid_col)
        self.clinical_pid_combo.grid(row=8, column=1, sticky="ew", padx=4, pady=4)
        ttk.Label(data_frame, text="Slide patient ID column").grid(row=9, column=0, sticky="w", padx=4, pady=4)
        self.slide_pid_combo = ttk.Combobox(data_frame, textvariable=self.slide_pid_col)
        self.slide_pid_combo.grid(row=9, column=1, sticky="ew", padx=4, pady=4)
        ttk.Label(data_frame, text="Slide filename column").grid(row=10, column=0, sticky="w", padx=4, pady=4)
        self.filename_combo = ttk.Combobox(data_frame, textvariable=self.filename_col)
        self.filename_combo.grid(row=10, column=1, sticky="ew", padx=4, pady=4)
        ttk.Checkbutton(
            data_frame,
            text="Require every mapped slide file to exist in every selected source",
            variable=self.require_all_slides,
        ).grid(row=11, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(data_frame, text="Output root").grid(row=12, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(data_frame, textvariable=self.output_root, state="readonly").grid(row=12, column=1, sticky="ew", padx=4, pady=4)
        ttk.Label(data_frame, text="Always .multimodal_experiments beside this script.").grid(row=13, column=1, sticky="w", padx=4, pady=(0, 6))

        ttk.Label(data_frame, text="Execution backend").grid(row=14, column=0, sticky="w", padx=4, pady=4)
        backend_frame = ttk.Frame(data_frame)
        backend_frame.grid(row=14, column=1, sticky="ew", padx=4, pady=4)
        ttk.Combobox(backend_frame, textvariable=self.execution_backend, values=["native", "wsl"], state="readonly", width=12).pack(side="left")
        ttk.Label(backend_frame, text="WSL distro").pack(side="left", padx=(12, 4))
        ttk.Entry(backend_frame, textvariable=self.wsl_distro, width=18).pack(side="left")
        ttk.Label(backend_frame, text="Python").pack(side="left", padx=(12, 4))
        ttk.Entry(backend_frame, textvariable=self.wsl_python, width=18).pack(side="left")
        ttk.Button(data_frame, text="Load / Refresh Data Columns & Targets", command=self.refresh_data_columns).grid(row=15, column=1, sticky="w", padx=4, pady=8)

        hp = ttk.LabelFrame(self.project_tab, text="Five-fold neural modelling defaults", padding=10)
        hp.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        fields = [
            ("Folds (fixed)", self.n_splits),
            ("Seed", self.seed),
            ("Max epochs", self.max_epochs),
            ("Early-stop patience", self.patience),
            ("Batch size", self.batch_size),
            ("Tile bag size", self.bag_size),
            ("Learning rate", self.learning_rate),
            ("Weight decay", self.weight_decay),
            ("DataLoader workers", self.num_workers),
            ("Bootstrap iterations", self.bootstrap_iterations),
            ("Device", self.device),
        ]
        for idx, (label, variable) in enumerate(fields):
            row, col = divmod(idx, 4)
            frame = ttk.Frame(hp)
            frame.grid(row=row, column=col, sticky="ew", padx=6, pady=4)
            ttk.Label(frame, text=label).pack(anchor="w")
            if label == "Device":
                ttk.Combobox(frame, textvariable=variable, values=["auto", "cuda", "cpu"], state="readonly", width=14).pack(fill="x")
            else:
                state = "readonly" if label == "Folds (fixed)" else "normal"
                ttk.Entry(frame, textvariable=variable, state=state, width=16).pack(fill="x")
        ttk.Checkbutton(hp, text="Mixed precision on CUDA", variable=self.mixed_precision).grid(row=3, column=0, sticky="w", padx=6, pady=6)

        architecture = ttk.LabelFrame(self.project_tab, text="Architecture defaults", padding=10)
        architecture.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(
            architecture,
            text=(
                "Tile: ViT dim=512, FF=512, heads=8, layers=2, dropout=0.25; "
                "TransMIL hidden=512. Slide: MLP hidden=512, layers=2, dropout=0.25."
            ),
        ).pack(anchor="w")
        ttk.Label(
            architecture,
            text="Clinical variables are fold-fitted, standardised/one-hot encoded, and passed to a small neural encoder. Missing selected values are never imputed; the patient is excluded.",
            wraplength=1260,
        ).pack(anchor="w", pady=(5, 0))

    def _build_sources_tab(self) -> None:
        self.sources_tab.columnconfigure(0, weight=3)
        self.sources_tab.columnconfigure(1, weight=2)
        self.sources_tab.rowconfigure(0, weight=1)
        left = ttk.LabelFrame(self.sources_tab, text="Configured image feature sources", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.sources_tree = ttk.Treeview(left, columns=("level", "extractor", "aggregation", "dir"), show="headings")
        for name, label, width in [
            ("level", "Level", 80),
            ("extractor", "Extractor / encoder", 180),
            ("aggregation", "Aggregation", 100),
            ("dir", "Resolved feature directory", 500),
        ]:
            self.sources_tree.heading(name, text=label)
            self.sources_tree.column(name, width=width, anchor="w")
        self.sources_tree.grid(row=0, column=0, sticky="nsew")
        self.sources_tree.bind("<<TreeviewSelect>>", self._source_selected)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.sources_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.sources_tree.configure(yscrollcommand=scrollbar.set)

        right = ttk.LabelFrame(self.sources_tab, text="Quick source builder", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(1, weight=1)

        ttk.Label(right, text="Dataset").grid(row=0, column=0, sticky="w", pady=4)
        self.source_dataset_combo = ttk.Combobox(right, textvariable=self.dataset, state="readonly")
        self.source_dataset_combo.grid(row=0, column=1, sticky="ew", pady=4)
        self.source_dataset_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dataset_changed())
        ttk.Button(right, text="Rescan", command=self.refresh_dataset_choices).grid(row=0, column=2, padx=4)

        ttk.Label(right, text="Feature level").grid(row=1, column=0, sticky="w", pady=4)
        level_combo = ttk.Combobox(right, textvariable=self.source_level, values=["tile", "slide"], state="readonly")
        level_combo.grid(row=1, column=1, sticky="ew", pady=4)
        level_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_source_level_changed())

        ttk.Label(right, text="Base extractor").grid(row=2, column=0, sticky="w", pady=4)
        self.extractor_combo = ttk.Combobox(right, textvariable=self.source_extractor, state="readonly")
        self.extractor_combo.grid(row=2, column=1, sticky="ew", pady=4)
        self.extractor_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_extractor_changed())

        ttk.Label(right, text="Slide encoding").grid(row=3, column=0, sticky="w", pady=4)
        self.slide_encoding_combo = ttk.Combobox(right, textvariable=self.source_slide_encoding, state="readonly")
        self.slide_encoding_combo.grid(row=3, column=1, sticky="ew", pady=4)
        self.slide_encoding_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_resolved_source())

        ttk.Label(right, text="Aggregation").grid(row=4, column=0, sticky="w", pady=4)
        self.aggregation_combo = ttk.Combobox(right, textvariable=self.source_aggregation, state="readonly")
        self.aggregation_combo.grid(row=4, column=1, sticky="ew", pady=4)
        self.aggregation_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_resolved_source())

        ttk.Label(right, text="Source ID").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Entry(right, textvariable=self.source_id).grid(row=5, column=1, sticky="ew", pady=4)

        ttk.Label(right, text="Resolved H5 directory").grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(right, textvariable=self.source_feature_dir, state="readonly").grid(row=6, column=1, sticky="ew", pady=4)
        ttk.Button(right, text="Manual Browse", command=self._browse_feature_dir).grid(row=6, column=2, padx=4)

        buttons = ttk.Frame(right)
        buttons.grid(row=7, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Button(buttons, text="Add / Update", command=self.add_or_update_source).pack(side="left", padx=3)
        ttk.Button(buttons, text="New", command=self.clear_source_form).pack(side="left", padx=3)
        ttk.Button(buttons, text="Delete", command=self.delete_source).pack(side="left", padx=3)
        ttk.Button(buttons, text="Validate H5 Files", command=self.validate_selected_source).pack(side="left", padx=3)

        self.source_info = tk.Text(right, height=18, wrap="word")
        self.source_info.grid(row=8, column=0, columnspan=3, sticky="nsew")
        right.rowconfigure(8, weight=1)
        self._sync_aggregation_options()

    def _build_features_tab(self) -> None:
        self.features_tab.columnconfigure(0, weight=2)
        self.features_tab.columnconfigure(1, weight=3)
        self.features_tab.rowconfigure(0, weight=1)
        left = ttk.LabelFrame(self.features_tab, text="Clinical feature sets", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.feature_sets_tree = ttk.Treeview(left, columns=("count", "target", "source"), show="headings")
        self.feature_sets_tree.heading("count", text="Features")
        self.feature_sets_tree.heading("target", text="Target hint")
        self.feature_sets_tree.heading("source", text="Source file")
        self.feature_sets_tree.column("count", width=80)
        self.feature_sets_tree.column("target", width=170)
        self.feature_sets_tree.column("source", width=300)
        self.feature_sets_tree.grid(row=0, column=0, sticky="nsew")
        self.feature_sets_tree.bind("<<TreeviewSelect>>", self._feature_set_selected)

        right = ttk.LabelFrame(self.features_tab, text="Feature-set editor", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(1, weight=1)
        right.rowconfigure(3, weight=1)
        ttk.Label(right, text="Feature-set ID").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(right, textvariable=self.feature_set_id).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Label(right, text="Target hint (optional)").grid(row=1, column=0, sticky="w", pady=4)
        self.feature_target_combo = ttk.Combobox(right, textvariable=self.feature_set_target)
        self.feature_target_combo.grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(right, text="One clinical variable per line").grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.feature_text = tk.Text(right, wrap="none")
        self.feature_text.grid(row=3, column=0, columnspan=2, sticky="nsew")
        buttons = ttk.Frame(right)
        buttons.grid(row=4, column=0, columnspan=2, sticky="ew", pady=10)
        ttk.Button(buttons, text="Load Feature List(s)", command=self.load_feature_set_dialog).pack(side="left", padx=3)
        ttk.Button(buttons, text="Save Feature List", command=self.save_feature_set_dialog).pack(side="left", padx=3)
        ttk.Button(buttons, text="Add / Update", command=self.add_or_update_feature_set).pack(side="left", padx=3)
        ttk.Button(buttons, text="New", command=self.clear_feature_set_form).pack(side="left", padx=3)
        ttk.Button(buttons, text="Delete", command=self.delete_feature_set).pack(side="left", padx=3)
        ttk.Button(buttons, text="Check Against Clinical CSV", command=self.check_feature_set_columns).pack(side="left", padx=3)

    def _build_experiments_tab(self) -> None:
        self.experiments_tab.columnconfigure(0, weight=3)
        self.experiments_tab.columnconfigure(1, weight=2)
        self.experiments_tab.rowconfigure(0, weight=1)
        left = ttk.LabelFrame(self.experiments_tab, text="Experiment queue", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        columns = ("target", "sources", "clinical", "fusion", "status")
        self.experiments_tree = ttk.Treeview(left, columns=columns, show="tree headings", selectmode="extended")
        self.experiments_tree.heading("#0", text="Experiment ID")
        self.experiments_tree.column("#0", width=250)
        widths = {"target": 180, "sources": 260, "clinical": 150, "fusion": 110, "status": 90}
        for col in columns:
            self.experiments_tree.heading(col, text=col.title())
            self.experiments_tree.column(col, width=widths[col], anchor="w")
        self.experiments_tree.grid(row=0, column=0, sticky="nsew")
        self.experiments_tree.bind("<<TreeviewSelect>>", self._experiment_selected)

        right = ttk.LabelFrame(self.experiments_tab, text="Experiment builder", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(1, weight=1)
        ttk.Label(right, text="Experiment ID").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(right, textvariable=self.experiment_id).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Label(right, text="Target").grid(row=1, column=0, sticky="w", pady=4)
        self.target_combo = ttk.Combobox(right, textvariable=self.experiment_target, state="readonly")
        self.target_combo.grid(row=1, column=1, sticky="ew", pady=4)
        self.target_combo.bind("<<ComboboxSelected>>", lambda _e: self._target_changed())
        ttk.Label(right, text="Clinical feature set").grid(row=2, column=0, sticky="w", pady=4)
        self.exp_feature_combo = ttk.Combobox(right, textvariable=self.experiment_feature_set, state="readonly")
        self.exp_feature_combo.grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Label(right, text="Fusion strategy").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(
            right,
            textvariable=self.experiment_fusion,
            values=["concat", "gated", "late_average"],
            state="readonly",
        ).grid(row=3, column=1, sticky="ew", pady=4)
        ttk.Label(right, text="Positive class (optional)").grid(row=4, column=0, sticky="w", pady=4)
        positive_row = ttk.Frame(right)
        positive_row.grid(row=4, column=1, sticky="ew", pady=4)
        positive_row.columnconfigure(0, weight=1)
        ttk.Entry(positive_row, textvariable=self.experiment_positive_class).grid(row=0, column=0, sticky="ew")
        ttk.Button(positive_row, text="Inspect", command=self.inspect_target_classes).grid(row=0, column=1, padx=(6, 0))
        ttk.Label(right, textvariable=self.target_info_text, wraplength=520).grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 6))
        ttk.Checkbutton(right, text="Include image-only and clinical-only controls", variable=self.include_controls).grid(row=6, column=1, sticky="w", pady=4)
        ttk.Label(right, text="Image sources (Ctrl/Shift for multiple)").grid(row=7, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.exp_sources_list = tk.Listbox(right, selectmode="extended", exportselection=False, height=8)
        self.exp_sources_list.grid(row=8, column=0, columnspan=2, sticky="nsew")
        right.rowconfigure(8, weight=1)
        buttons = ttk.Frame(right)
        buttons.grid(row=9, column=0, columnspan=2, sticky="ew", pady=10)
        ttk.Button(buttons, text="Add / Update", command=self.add_or_update_experiment).pack(side="left", padx=3)
        ttk.Button(buttons, text="Clone", command=self.clone_experiment).pack(side="left", padx=3)
        ttk.Button(buttons, text="New", command=self.clear_experiment_form).pack(side="left", padx=3)
        ttk.Button(buttons, text="Remove", command=self.remove_experiments).pack(side="left", padx=3)
        ttk.Button(buttons, text="Preview Eligible Cohort", command=self.preview_cohort).pack(side="left", padx=3)
        ttk.Button(buttons, text="Expand Grid", command=self.open_grid_dialog).pack(side="left", padx=3)

    def _build_run_tab(self) -> None:
        self.run_tab.columnconfigure(0, weight=1)
        self.run_tab.rowconfigure(3, weight=1)
        actions = ttk.LabelFrame(self.run_tab, text="Execution", padding=10)
        actions.grid(row=0, column=0, sticky="ew")
        ttk.Button(actions, text="Validate Selected", command=lambda: self.run_selected(validate_only=True)).pack(side="left", padx=4)
        ttk.Button(actions, text="Run Selected", command=lambda: self.run_selected(validate_only=False)).pack(side="left", padx=4)
        ttk.Button(actions, text="Run / Resume All", command=self.run_all).pack(side="left", padx=4)
        ttk.Button(actions, text="Aggregate Reports", command=self.aggregate_reports).pack(side="left", padx=4)
        ttk.Button(actions, text="Open Output Folder", command=self.open_output_folder).pack(side="left", padx=4)
        ttk.Label(actions, textvariable=self.progress_text).pack(side="right", padx=8)

        progress = ttk.LabelFrame(self.run_tab, text="Persistent progress", padding=10)
        progress.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        progress.columnconfigure(1, weight=1)
        ttk.Label(progress, text="Project").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Progressbar(progress, variable=self.project_progress_value, maximum=100).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(progress, text="Current fold / epoch").grid(row=1, column=0, sticky="w", padx=4)
        ttk.Progressbar(progress, variable=self.current_progress_value, maximum=100).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Label(progress, textvariable=self.current_text).grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=4)

        status = ttk.LabelFrame(self.run_tab, text="Experiment status", padding=8)
        status.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.status_tree = ttk.Treeview(status, columns=("status", "target", "n", "auc", "folder"), show="tree headings", height=8)
        self.status_tree.heading("#0", text="Experiment")
        self.status_tree.column("#0", width=250)
        for col, label, width in [
            ("status", "Status", 110),
            ("target", "Target", 190),
            ("n", "N", 70),
            ("auc", "Best fused AUC", 120),
            ("folder", "Output folder", 650),
        ]:
            self.status_tree.heading(col, text=label)
            self.status_tree.column(col, width=width, anchor="w")
        self.status_tree.pack(fill="x")

        log_frame = ttk.LabelFrame(self.run_tab, text="Live log", padding=8)
        log_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, wrap="word")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)

    # ---------------- Data and project ----------------
    def refresh_dataset_choices(self) -> None:
        root = Path(self.preprocessing_root.get().strip())
        datasets = discover_datasets(root)
        self.dataset_combo["values"] = datasets
        self.source_dataset_combo["values"] = datasets
        current = self.dataset.get().strip()
        preferred = "DLBCL-Morphology_v1_FINAL"
        if current not in datasets:
            self.dataset.set(preferred if preferred in datasets else (datasets[0] if datasets else ""))
        self._refresh_extractor_choices()
        if root.exists():
            self._append_gui_log(
                f"Discovered {len(datasets)} preprocessing dataset(s) under {root}."
            )
        else:
            self._append_gui_log(
                f"Preprocessing root is unavailable: {root}. Choose the WSL .preprocessing folder in Tab 1."
            )

    def _on_dataset_changed(self) -> None:
        self.config.setdefault("data", {})["dataset"] = self.dataset.get().strip()
        self._refresh_extractor_choices()

    def _browse_preprocessing_root(self) -> None:
        current = self.preprocessing_root.get().strip()
        initial = current if current and Path(current).exists() else str(SCRIPT_DIR)
        path = filedialog.askdirectory(initialdir=initial)
        if path:
            self.preprocessing_root.set(path)
            self.config.setdefault("data", {})["preprocessing_root"] = path
            self.refresh_dataset_choices()

    def _browse_feature_set_bundle(self) -> None:
        current = self.feature_set_file.get().strip()
        kwargs: dict[str, Any] = {
            "filetypes": [
                ("Feature lists or bundles", "*.txt *.yaml *.yml *.json"),
                ("All files", "*.*"),
            ]
        }
        if current:
            current_path = Path(current)
            if current_path.parent.exists():
                kwargs["initialdir"] = str(current_path.parent)
            kwargs["initialfile"] = current_path.name
        path = filedialog.askopenfilename(**kwargs)
        if path:
            self.feature_set_file.set(path)
            self.config.setdefault("data", {})["feature_set_file"] = path
            self._import_feature_set_bundle(path, notify=True)

    def _browse_clinical(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Tables", "*.csv *.xlsx *.xls"), ("All files", "*.*")])
        if path:
            self.clinical_table.set(path)
            self.targets_file.set(path)
            self.refresh_data_columns()

    def _browse_slide_table(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Tables", "*.csv *.xlsx *.xls"), ("All files", "*.*")])
        if path:
            self.slide_table.set(path)
            self.refresh_data_columns()

    def _browse_targets(self) -> None:
        # Retained for backwards compatibility; targets now come from the clinical table.
        self.targets_file.set(self.clinical_table.get())
        self.refresh_data_columns()

    def refresh_data_columns(self) -> None:
        try:
            clinical_path = Path(self.clinical_table.get())
            if clinical_path.exists():
                df = pd.read_excel(clinical_path, nrows=5000, dtype=object) if clinical_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(clinical_path, nrows=5000, dtype=object)
                self.clinical_columns = [str(c) for c in df.columns]
                self.clinical_pid_combo["values"] = self.clinical_columns
                self.targets_file.set(str(clinical_path))
                self.targets_registry = load_targets_file(clinical_path)
                target_names = sorted(self.targets_registry, key=str.lower)
                self.target_combo["values"] = target_names
                self.feature_target_combo["values"] = target_names
            else:
                self.clinical_columns = []
                self.targets_registry = {}
                self.target_combo["values"] = []
                self.feature_target_combo["values"] = []

            slide_path = Path(self.slide_table.get())
            if slide_path.exists():
                df = pd.read_excel(slide_path, nrows=5, dtype=object) if slide_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(slide_path, nrows=5, dtype=object)
                columns = [str(c) for c in df.columns]
                self.slide_pid_combo["values"] = columns
                self.filename_combo["values"] = columns

            self._update_target_info()
            self._append_gui_log(
                f"Data columns refreshed; {len(self.targets_registry)} categorical target candidate(s) enumerated from the clinical table."
            )
        except Exception as exc:
            messagebox.showerror("Data read error", str(exc))

    def _sync_config_from_ui(self) -> dict[str, Any]:
        self.config["project"]["name"] = self.project_name.get().strip() or "HAEOS_Multimodal_Project"
        self.config["project"]["output_root"] = ".multimodal_experiments"
        self.config["project"]["execution_backend"] = self.execution_backend.get()
        self.config["project"]["wsl_distro"] = self.wsl_distro.get().strip() or "Ubuntu-22.04"
        self.config["project"]["wsl_python"] = self.wsl_python.get().strip() or "python3"
        self.config["data"].update(
            {
                "dataset": self.dataset.get().strip(),
                "preprocessing_root": self.preprocessing_root.get().strip(),
                "clinical_table": self.clinical_table.get().strip(),
                "slide_table": self.slide_table.get().strip(),
                "targets_file": self.clinical_table.get().strip(),
                "feature_set_file": self.feature_set_file.get().strip(),
                "clinical_patient_id_column": self.clinical_pid_col.get().strip(),
                "slide_patient_id_column": self.slide_pid_col.get().strip(),
                "slide_filename_column": self.filename_col.get().strip(),
                "require_all_slide_files": bool(self.require_all_slides.get()),
            }
        )
        self.config["cv"].update({"n_splits": 5, "seed": int(self.seed.get()), "shuffle": True})
        self.config["training"].update(
            {
                "max_epochs": int(self.max_epochs.get()),
                "patience": int(self.patience.get()),
                "batch_size": int(self.batch_size.get()),
                "bag_size": int(self.bag_size.get()),
                "learning_rate": float(self.learning_rate.get()),
                "weight_decay": float(self.weight_decay.get()),
                "num_workers": int(self.num_workers.get()),
                "mixed_precision": bool(self.mixed_precision.get()),
                "bootstrap_iterations": int(self.bootstrap_iterations.get()),
                "device": self.device.get(),
                "early_stop_min_delta": 1.0e-4,
            }
        )
        # Page 1 is the single source of truth for shared modelling settings.
        # Strip legacy snapshots so old queued experiments inherit current values.
        for experiment in self.config.get("experiments", []):
            experiment.pop("cv", None)
            experiment.pop("training", None)
            experiment.pop("models", None)
        return self.config

    def _load_config_into_ui(self) -> None:
        cfg = self.config
        self._apply_script_defaults(cfg)
        self.project_name.set(cfg["project"].get("name", "DLBCL_Multimodal_v1"))
        self.dataset.set(cfg["data"].get("dataset", ""))
        self.preprocessing_root.set(cfg["data"].get("preprocessing_root", str(DEFAULT_PREPROCESSING_ROOT)))
        self.clinical_table.set(cfg["data"].get("clinical_table", str(DEFAULT_CLINICAL_TABLE)))
        self.slide_table.set(cfg["data"].get("slide_table", str(DEFAULT_SLIDE_TABLE)))
        self.feature_set_file.set(cfg["data"].get("feature_set_file", str(DEFAULT_FEATURE_SET_FILE)))
        self.targets_file.set(cfg["data"].get("clinical_table", str(DEFAULT_CLINICAL_TABLE)))
        self.clinical_pid_col.set(cfg["data"].get("clinical_patient_id_column", "PATIENT"))
        self.slide_pid_col.set(cfg["data"].get("slide_patient_id_column", "PATIENT"))
        self.filename_col.set(cfg["data"].get("slide_filename_column", "FILENAME"))
        self.require_all_slides.set(bool(cfg["data"].get("require_all_slide_files", False)))
        self.output_root.set(str(SCRIPT_DIR / ".multimodal_experiments"))
        self.execution_backend.set(str(cfg["project"].get("execution_backend", "native")))
        self.wsl_distro.set(str(cfg["project"].get("wsl_distro", "Ubuntu-22.04")))
        self.wsl_python.set(str(cfg["project"].get("wsl_python", "python3")))
        self.seed.set(int(cfg["cv"].get("seed", 42)))
        training = cfg["training"]
        self.max_epochs.set(int(training.get("max_epochs", 100)))
        self.patience.set(int(training.get("patience", 20)))
        self.batch_size.set(int(training.get("batch_size", 16)))
        self.bag_size.set(int(training.get("bag_size", 512)))
        self.learning_rate.set(str(training.get("learning_rate", 1e-4)))
        self.weight_decay.set(str(training.get("weight_decay", 1e-4)))
        self.num_workers.set(int(training.get("num_workers", 0)))
        self.mixed_precision.set(bool(training.get("mixed_precision", True)))
        self.bootstrap_iterations.set(int(training.get("bootstrap_iterations", 500)))
        self.device.set(str(training.get("device", "auto")))
        self.refresh_dataset_choices()
        self.refresh_data_columns()
        self._refresh_all()

    def new_project(self) -> None:
        if not messagebox.askyesno("New project", "Clear the current unsaved project?"):
            return
        self.config = deepcopy(DEFAULT_CONFIG)
        self._apply_script_defaults(self.config)
        self.project_path = None
        self._load_config_into_ui()
        self.clear_source_form()
        self.clear_feature_set_form()
        self.clear_experiment_form()

    def save_project_dialog(self) -> None:
        self._sync_config_from_ui()
        initial = self.project_path or (SCRIPT_DIR / f"{slug(self.project_name.get())}.yaml")
        path = filedialog.asksaveasfilename(
            initialdir=str(initial.parent),
            initialfile=initial.name,
            defaultextension=".yaml",
            filetypes=[("YAML", "*.yaml *.yml"), ("JSON", "*.json")],
        )
        if path:
            self.project_path = save_project(path, self.config)
            self._append_gui_log(f"Project saved: {self.project_path}")

    def load_project_dialog(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Project", "*.yaml *.yml *.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.config = load_project(path)
            self.project_path = Path(path)
            self._load_config_into_ui()
            self._append_gui_log(f"Project loaded: {path}")
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))

    # ---------------- Sources ----------------
    def _sync_aggregation_options(self) -> None:
        if self.source_level.get() == "tile":
            values = ["vit", "trans_mil"]
            if self.source_aggregation.get() not in values:
                self.source_aggregation.set("vit")
            if hasattr(self, "slide_encoding_combo"):
                self.slide_encoding_combo.configure(state="disabled")
        else:
            values = ["mlp"]
            self.source_aggregation.set("mlp")
            if hasattr(self, "slide_encoding_combo"):
                self.slide_encoding_combo.configure(state="readonly")
        if hasattr(self, "aggregation_combo"):
            self.aggregation_combo["values"] = values

    def _refresh_extractor_choices(self) -> None:
        extractors = discover_extractors(Path(self.preprocessing_root.get()), self.dataset.get(), self.source_level.get())
        if hasattr(self, "extractor_combo"):
            self.extractor_combo["values"] = extractors
        current = self.source_extractor.get().strip()
        if current not in extractors:
            preferred = "h-optimus-0"
            self.source_extractor.set(preferred if preferred in extractors else (extractors[0] if extractors else ""))
        self._refresh_slide_encoding_choices()
        self._update_resolved_source()

    def _refresh_slide_encoding_choices(self) -> None:
        extractor = self.source_extractor.get().strip()
        dataset = self.dataset.get().strip()
        tile_dir = tile_feature_dir(Path(self.preprocessing_root.get()), dataset, extractor)
        discovered = discover_slide_encodings(tile_dir) if extractor and dataset else []
        self.slide_encoding_paths = {label: path for label, path in discovered}
        labels = list(self.slide_encoding_paths)
        if hasattr(self, "slide_encoding_combo"):
            self.slide_encoding_combo["values"] = labels
        current = self.source_slide_encoding.get().strip()
        if current not in labels:
            self.source_slide_encoding.set(labels[0] if labels else "")

    def _on_source_level_changed(self) -> None:
        self._sync_aggregation_options()
        self._refresh_extractor_choices()

    def _on_extractor_changed(self) -> None:
        self._refresh_slide_encoding_choices()
        self._update_resolved_source()

    def _suggest_source_id(self) -> str:
        extractor = self.source_extractor.get().strip() or "extractor"
        level = self.source_level.get().strip()
        aggregation = self.source_aggregation.get().strip()
        if level == "slide":
            encoding = self.source_slide_encoding.get().strip().split(" / ")[-1]
            encoding = encoding.split("-slide-")[0] if "-slide-" in encoding else encoding
            return slug(f"{extractor}-{encoding or 'slide'}-{aggregation}")
        return slug(f"{extractor}-tile-{aggregation}")

    def _update_resolved_source(self) -> None:
        dataset = self.dataset.get().strip()
        extractor = self.source_extractor.get().strip()
        if not dataset or not extractor:
            self.source_feature_dir.set("")
            return
        base = tile_feature_dir(Path(self.preprocessing_root.get()), dataset, extractor)
        if self.source_level.get() == "slide":
            selected = self.source_slide_encoding.get().strip()
            path = self.slide_encoding_paths.get(selected)
            self.source_feature_dir.set(str(path) if path else "")
        else:
            self.source_feature_dir.set(str(base))
        self.source_id.set(self._suggest_source_id())
        self._show_source_discovery_summary()

    def _show_source_discovery_summary(self) -> None:
        if not hasattr(self, "source_info"):
            return
        path = Path(self.source_feature_dir.get().strip()) if self.source_feature_dir.get().strip() else None
        lines = [
            f"Dataset: {self.dataset.get() or '(none)'}",
            f"Base extractor: {self.source_extractor.get() or '(none)'}",
            f"Level: {self.source_level.get()}",
            f"Aggregation: {self.source_aggregation.get()}",
        ]
        if self.source_level.get() == "slide":
            lines.append(f"Slide encoding: {self.source_slide_encoding.get() or '(none discovered)'}")
        lines.append(f"Resolved directory: {path or '(none)'}")
        if path:
            lines.append(f"Directory exists: {path.exists()}")
        self.source_info.delete("1.0", "end")
        self.source_info.insert("end", "\n".join(lines))

    def _browse_feature_dir(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.source_feature_dir.set(path)
            self.source_id.set(self._suggest_source_id())

    def add_or_update_source(self) -> None:
        source_id = slug(self.source_id.get() or self._suggest_source_id())
        if not source_id:
            messagebox.showerror("Missing source ID", "Enter a source ID.")
            return
        feature_dir = Path(self.source_feature_dir.get().strip())
        if not feature_dir.exists():
            messagebox.showerror("Missing directory", f"Feature directory does not exist:\n{feature_dir}")
            return
        level = self.source_level.get()
        aggregation = self.source_aggregation.get()
        if level == "tile" and aggregation not in {"vit", "trans_mil"}:
            messagebox.showerror("Invalid aggregation", "Tile features require ViT or TransMIL.")
            return
        if level == "slide" and aggregation != "mlp":
            messagebox.showerror("Invalid aggregation", "Slide features require MLP.")
            return
        extractor = self.source_extractor.get().strip() or source_id
        slide_encoding = self.source_slide_encoding.get().strip() if level == "slide" else ""
        label = extractor if level == "tile" else f"{extractor} + {slide_encoding.split(' / ')[-1]}"
        self.config["image_sources"][source_id] = {
            "dataset": self.dataset.get().strip(),
            "level": level,
            "extractor": label,
            "base_extractor": extractor,
            "slide_encoding": slide_encoding,
            "feature_dir": str(feature_dir),
            "aggregation": aggregation,
        }
        self.source_id.set(source_id)
        self._refresh_sources()
        self._append_gui_log(f"Image source saved: {source_id}")

    def clear_source_form(self) -> None:
        self.source_id.set("")
        self.source_level.set("tile")
        self.source_aggregation.set("vit")
        self._sync_aggregation_options()
        self._refresh_extractor_choices()
        self._update_resolved_source()

    def delete_source(self) -> None:
        selected = self.sources_tree.selection()
        if not selected:
            return
        source_id = selected[0]
        used = [exp["id"] for exp in self.config["experiments"] if source_id in exp.get("image_sources", [])]
        if used:
            messagebox.showerror("Source in use", f"This source is used by: {', '.join(used)}")
            return
        self.config["image_sources"].pop(source_id, None)
        self.clear_source_form()
        self._refresh_sources()

    def _source_selected(self, _event=None) -> None:
        selected = self.sources_tree.selection()
        if not selected:
            return
        source_id = selected[0]
        spec = self.config["image_sources"][source_id]
        if spec.get("dataset"):
            self.dataset.set(spec.get("dataset", self.dataset.get()))
        self.source_id.set(source_id)
        self.source_level.set(spec["level"])
        self.source_extractor.set(spec.get("base_extractor") or spec.get("extractor", "").split(" + ")[0])
        self._sync_aggregation_options()
        self._refresh_slide_encoding_choices()
        self.source_slide_encoding.set(spec.get("slide_encoding", ""))
        self.source_feature_dir.set(spec["feature_dir"])
        self.source_aggregation.set(spec["aggregation"])
        self._show_source_discovery_summary()

    def validate_selected_source(self) -> None:
        path = Path(self.source_feature_dir.get().strip())
        if not path.exists():
            messagebox.showerror("Missing directory", str(path))
            return
        files = []
        for item in path.rglob("*.h5"):
            if self.source_level.get() == "tile" and ".slide_encodings" in item.parts:
                continue
            files.append(item)
        counts: dict[str, int] = {}
        for item in files:
            counts[item.name] = counts.get(item.name, 0) + 1
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        text = f"H5 files found: {len(files)}\n"
        text += f"Duplicate basenames: {len(duplicates)}\n"
        text += f"Resolved path: {path}\n"
        if duplicates:
            text += "\nDuplicate names:\n" + "\n".join(duplicates[:20])
        self.source_info.delete("1.0", "end")
        self.source_info.insert("end", text)

    # ---------------- Feature sets ----------------
    def _feature_lines(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for line in self.feature_text.get("1.0", "end").splitlines():
            value = line.strip()
            if value and value not in seen:
                seen.add(value)
                out.append(value)
        return out

    def _import_feature_set_bundle(self, path: str | Path, *, notify: bool) -> list[str]:
        spec = load_feature_set_file(path)
        bundled = spec.get("feature_sets")
        imported_ids: list[str] = []
        if isinstance(bundled, dict):
            for raw_name, raw_spec in bundled.items():
                set_id = slug(raw_name)
                self.config["clinical_feature_sets"][set_id] = {
                    "features": list(raw_spec.get("features", [])),
                    "target": str(raw_spec.get("target", "")),
                    "source_file": str(raw_spec.get("source_file", path)),
                }
                imported_ids.append(set_id)
            total_features = sum(len(v.get("features", [])) for v in bundled.values())
            self._append_gui_log(
                f"Imported {len(imported_ids)} clinical feature sets "
                f"({total_features} listed variables) from {path}"
            )
        else:
            set_id = slug(spec.get("name") or Path(path).stem)
            self.config["clinical_feature_sets"][set_id] = {
                "features": list(spec.get("features", [])),
                "target": str(spec.get("target", "")),
                "source_file": str(spec.get("source_file", path)),
            }
            imported_ids.append(set_id)
            self._append_gui_log(
                f"Imported clinical feature set {set_id} "
                f"({len(spec.get('features', []))} variables) from {path}"
            )

        self.feature_set_file.set(str(path))
        self.config.setdefault("data", {})["feature_set_file"] = str(path)
        self._refresh_feature_sets()
        if imported_ids:
            first_id = imported_ids[0]
            first = self.config["clinical_feature_sets"][first_id]
            self.feature_set_id.set(first_id)
            self.feature_set_target.set(first.get("target", ""))
            self.feature_text.delete("1.0", "end")
            self.feature_text.insert("end", "\n".join(first.get("features", [])))
        if notify:
            messagebox.showinfo(
                "Feature-set bundle imported",
                f"Imported {len(imported_ids)} named clinical feature set(s):\n\n"
                + "\n".join(imported_ids),
            )
        return imported_ids

    def _autoload_feature_sets_if_empty(self) -> None:
        if self.config.get("clinical_feature_sets"):
            return
        path_text = self.feature_set_file.get().strip()
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists():
            self._append_gui_log(
                f"No clinical feature sets are loaded and the default bundle was not found: {path}"
            )
            return
        try:
            self._import_feature_set_bundle(path, notify=False)
        except Exception as exc:
            self._append_gui_log(f"Automatic feature-set import failed: {exc}")

    def load_feature_set_dialog(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Feature lists or bundles", "*.txt *.yaml *.yml *.json"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self._import_feature_set_bundle(path, notify=True)
        except Exception as exc:
            messagebox.showerror("Feature-list error", str(exc))

    def save_feature_set_dialog(self) -> None:
        features = self._feature_lines()
        if not features:
            messagebox.showerror("Empty feature set", "There are no clinical variables to save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("HELLO_ML text", "*.txt"), ("YAML", "*.yaml *.yml"), ("JSON", "*.json")],
        )
        if path:
            save_feature_set_file(
                path,
                name=self.feature_set_id.get().strip() or Path(path).stem,
                features=features,
                dataset=self.dataset.get().strip(),
                target=self.feature_set_target.get().strip(),
            )
            self._append_gui_log(f"Feature list saved: {path}")

    def add_or_update_feature_set(self) -> None:
        set_id = slug(self.feature_set_id.get())
        features = self._feature_lines()
        if not set_id or not features:
            messagebox.showerror("Incomplete feature set", "Enter a feature-set ID and at least one variable.")
            return
        self.config["clinical_feature_sets"][set_id] = {
            "features": features,
            "target": self.feature_set_target.get().strip(),
            "source_file": self.config["clinical_feature_sets"].get(set_id, {}).get("source_file", ""),
        }
        self.feature_set_id.set(set_id)
        self._refresh_feature_sets()
        self._append_gui_log(f"Clinical feature set saved: {set_id} ({len(features)} variables)")

    def clear_feature_set_form(self) -> None:
        self.feature_set_id.set("")
        self.feature_set_target.set("")
        self.feature_text.delete("1.0", "end")

    def delete_feature_set(self) -> None:
        selected = self.feature_sets_tree.selection()
        if not selected:
            return
        set_id = selected[0]
        used = [exp["id"] for exp in self.config["experiments"] if exp.get("clinical_feature_set") == set_id]
        if used:
            messagebox.showerror("Feature set in use", f"This set is used by: {', '.join(used)}")
            return
        self.config["clinical_feature_sets"].pop(set_id, None)
        self.clear_feature_set_form()
        self._refresh_feature_sets()

    def _feature_set_selected(self, _event=None) -> None:
        selected = self.feature_sets_tree.selection()
        if not selected:
            return
        set_id = selected[0]
        spec = self.config["clinical_feature_sets"][set_id]
        self.feature_set_id.set(set_id)
        self.feature_set_target.set(spec.get("target", ""))
        self.feature_text.delete("1.0", "end")
        self.feature_text.insert("end", "\n".join(spec.get("features", [])))

    def check_feature_set_columns(self) -> None:
        if not self.clinical_columns:
            self.refresh_data_columns()
        features = self._feature_lines()
        missing = [f for f in features if f not in self.clinical_columns]
        if missing:
            messagebox.showwarning("Missing columns", "Not found in clinical table:\n" + "\n".join(missing))
        else:
            messagebox.showinfo("Feature set valid", f"All {len(features)} variables exist in the clinical table.")

    # ---------------- Experiments ----------------
    def _selected_source_ids(self) -> list[str]:
        return [self.exp_sources_list.get(i) for i in self.exp_sources_list.curselection()]

    def _update_target_info(self) -> None:
        target = self.experiment_target.get().strip()
        spec = self.targets_registry.get(target, {}) if target else {}
        categories = [str(x) for x in spec.get("categories", [])]
        counts = spec.get("class_counts", {}) or {}
        if not target:
            self.target_info_text.set("Choose a target to enumerate classes from the clinical table.")
            return
        if not categories:
            self.target_info_text.set(f"{target}: not currently recognised as a 2-20 class categorical target.")
            return
        count_text = ", ".join(f"{category}={counts.get(category, '?')}" for category in categories)
        self.target_info_text.set(f"Enumerated classes ({len(categories)}): {count_text}")

    def inspect_target_classes(self) -> None:
        self._update_target_info()
        target = self.experiment_target.get().strip()
        spec = self.targets_registry.get(target, {}) if target else {}
        categories = [str(x) for x in spec.get("categories", [])]
        if not categories:
            messagebox.showwarning("Target not enumerated", self.target_info_text.get())
            return
        counts = spec.get("class_counts", {}) or {}
        lines = [f"Target: {target}", "", "Classes before any image/clinical complete-case filtering:"]
        lines.extend(f"  {category}: {counts.get(category, 0)}" for category in categories)
        lines.append("")
        lines.append("The eligible-cohort preview will show the final class balance after slide matching and selected-feature filtering.")
        messagebox.showinfo("Target class enumeration", "\n".join(lines))

    def _target_changed(self) -> None:
        target = self.experiment_target.get().strip()
        spec = self.targets_registry.get(target, {})
        if spec and spec.get("true_class") is not None:
            self.experiment_positive_class.set(str(spec["true_class"]))
        elif spec.get("categories") and not self.experiment_positive_class.get().strip():
            self.experiment_positive_class.set(str(spec["categories"][-1]))
        if not self.experiment_id.get().strip() and target:
            self.experiment_id.set(slug(f"{target}-{self.experiment_fusion.get()}"))
        self._update_target_info()

    def add_or_update_experiment(self) -> None:
        target = self.experiment_target.get().strip()
        feature_set = self.experiment_feature_set.get().strip()
        source_ids = self._selected_source_ids()
        fusion = self.experiment_fusion.get()
        if not target or not feature_set or not source_ids:
            messagebox.showerror("Incomplete experiment", "Choose a target, clinical feature set, and at least one image source.")
            return
        spec = self.targets_registry.get(target, {})
        categories = [str(x) for x in spec.get("categories", [])]
        if len(categories) < 2:
            messagebox.showerror("Target not enumerated", "The selected target must have at least two enumerated classes in the clinical table.")
            return
        exp_id = slug(self.experiment_id.get() or f"{target}-{'-'.join(source_ids)}-{feature_set}-{fusion}")
        experiment: dict[str, Any] = {
            "id": exp_id,
            "target": target,
            "image_sources": source_ids,
            "clinical_feature_set": feature_set,
            "fusion": fusion,
            "include_controls": True if fusion == "late_average" else bool(self.include_controls.get()),
        }
        positive = self.experiment_positive_class.get().strip()
        if positive:
            experiment["positive_class"] = positive
        experiment["categories"] = categories
        existing = next((i for i, exp in enumerate(self.config["experiments"]) if exp["id"] == exp_id), None)
        if existing is None:
            self.config["experiments"].append(experiment)
        else:
            self.config["experiments"][existing] = experiment
        self.experiment_id.set(exp_id)
        self._refresh_experiments()
        self._append_gui_log(f"Experiment queued: {exp_id}")

    def clear_experiment_form(self) -> None:
        self.experiment_id.set("")
        self.experiment_target.set("")
        self.experiment_positive_class.set("")
        self.experiment_fusion.set("concat")
        self.include_controls.set(True)
        self.exp_sources_list.selection_clear(0, "end")
        self._update_target_info()

    def _experiment_selected(self, _event=None) -> None:
        selected = self.experiments_tree.selection()
        if len(selected) != 1:
            return
        exp = next((x for x in self.config["experiments"] if x["id"] == selected[0]), None)
        if not exp:
            return
        self.experiment_id.set(exp["id"])
        self.experiment_target.set(exp["target"])
        self.experiment_feature_set.set(exp["clinical_feature_set"])
        self.experiment_fusion.set(exp.get("fusion", "concat"))
        self.experiment_positive_class.set(str(exp.get("positive_class", "")))
        self.include_controls.set(bool(exp.get("include_controls", True)))
        self.exp_sources_list.selection_clear(0, "end")
        values = list(self.exp_sources_list.get(0, "end"))
        for source_id in exp.get("image_sources", []):
            if source_id in values:
                self.exp_sources_list.selection_set(values.index(source_id))
        self._update_target_info()

    def clone_experiment(self) -> None:
        selected = self.experiments_tree.selection()
        if len(selected) != 1:
            return
        exp = deepcopy(next(x for x in self.config["experiments"] if x["id"] == selected[0]))
        base = exp["id"] + "-copy"
        candidate = base
        counter = 2
        ids = {x["id"] for x in self.config["experiments"]}
        while candidate in ids:
            candidate = f"{base}-{counter}"
            counter += 1
        exp["id"] = candidate
        self.config["experiments"].append(exp)
        self._refresh_experiments()

    def remove_experiments(self) -> None:
        selected = set(self.experiments_tree.selection())
        if not selected:
            return
        self.config["experiments"] = [exp for exp in self.config["experiments"] if exp["id"] not in selected]
        self._refresh_experiments()

    def _experiment_from_form(self) -> dict[str, Any]:
        target = self.experiment_target.get().strip()
        feature_set = self.experiment_feature_set.get().strip()
        sources = self._selected_source_ids()
        if not target or not feature_set or not sources:
            raise ValueError("Choose a target, feature set, and image source(s).")
        spec = self.targets_registry.get(target, {})
        categories = [str(x) for x in spec.get("categories", [])]
        if len(categories) < 2:
            raise ValueError("The target has not been enumerated as a categorical target from the clinical table.")
        exp = {
            "id": slug(self.experiment_id.get() or "preview"),
            "target": target,
            "image_sources": sources,
            "clinical_feature_set": feature_set,
            "fusion": self.experiment_fusion.get(),
            "include_controls": True,
        }
        positive = self.experiment_positive_class.get().strip()
        if positive:
            exp["positive_class"] = positive
        exp["categories"] = categories
        return resolve_experiment(self._sync_config_from_ui(), exp)

    def preview_cohort(self) -> None:
        try:
            exp = self._experiment_from_form()
            bundle = build_cohort(self.config, exp)
            summary = bundle.summary
            lines = [
                f"Target: {summary['target']}",
                f"Image source(s): {', '.join(summary['image_sources'])}",
                f"Clinical feature set: {summary['clinical_feature_set']}",
                "",
                f"Clinical patients: {summary['unique_clinical_patients']}",
                f"Slide-mapped patients: {summary['unique_slide_patients']}",
                f"Target + image eligible: {summary['target_and_image_eligible_n']}",
                f"Balance before clinical complete-case filtering: {summary['target_and_image_class_balance']}",
                f"Final paired cohort: {summary['final_paired_n']}",
                f"Final class balance: {summary['final_class_balance']}",
                f"Excluded: {summary['excluded_n']}",
                f"Exclusion reasons: {summary['exclusion_reason_counts']}",
                "",
                "Missingness among selected clinical variables:",
            ]
            lines.extend(f"  {k}: {v}" for k, v in summary["missingness_by_feature"].items())
            messagebox.showinfo("Eligible cohort preview", "\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Cohort preview failed", str(exc))

    def open_grid_dialog(self) -> None:
        if not self.config["image_sources"] or not self.config["clinical_feature_sets"]:
            messagebox.showerror("Grid unavailable", "Add image sources and clinical feature sets first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Expand a simple experiment grid")
        win.geometry("850x600")
        lists = {}
        options = [
            ("Targets", sorted(self.targets_registry) or self.clinical_columns),
            ("Image sources", sorted(self.config["image_sources"])),
            ("Clinical feature sets", sorted(self.config["clinical_feature_sets"])),
            ("Fusion", ["concat", "gated", "late_average"]),
        ]
        for col, (label, values) in enumerate(options):
            frame = ttk.LabelFrame(win, text=label, padding=6)
            frame.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)
            box = tk.Listbox(frame, selectmode="extended", exportselection=False)
            box.pack(fill="both", expand=True)
            for value in values:
                box.insert("end", value)
            lists[label] = box
            win.columnconfigure(col, weight=1)
        win.rowconfigure(0, weight=1)
        info = tk.StringVar(value="Select values. Grid generation creates one image source per experiment; multi-source experiments remain manual.")
        ttk.Label(win, textvariable=info, wraplength=800).grid(row=1, column=0, columnspan=4, sticky="w", padx=8, pady=6)

        def selected(label: str) -> list[str]:
            box = lists[label]
            return [box.get(i) for i in box.curselection()]

        def preview() -> None:
            counts = [len(selected(label)) for label, _ in options]
            total = int(np_product(counts)) if all(counts) else 0
            info.set(f"{counts[0]} targets × {counts[1]} sources × {counts[2]} feature sets × {counts[3]} fusion methods = {total} experiments")

        def generate() -> None:
            values = {label: selected(label) for label, _ in options}
            if any(not values[label] for label, _ in options):
                messagebox.showerror("Incomplete grid", "Select at least one value in every column.", parent=win)
                return
            existing_ids = {str(exp.get("id", "")) for exp in self.config["experiments"]}
            existing_keys = {
                (
                    str(exp.get("target", "")),
                    tuple(str(x) for x in exp.get("image_sources", [])),
                    str(exp.get("clinical_feature_set", "")),
                    str(exp.get("fusion", "")),
                )
                for exp in self.config["experiments"]
            }
            added = 0
            skipped = 0
            for target in values["Targets"]:
                for source in values["Image sources"]:
                    for feature_set in values["Clinical feature sets"]:
                        for fusion in values["Fusion"]:
                            semantic_key = (target, (source,), feature_set, fusion)
                            if semantic_key in existing_keys:
                                skipped += 1
                                continue

                            # Long target/source/feature-set names can exceed slug's
                            # 80-character limit. A deterministic hash suffix keeps
                            # every Cartesian-grid combination uniquely addressable.
                            identity = {
                                "target": target,
                                "image_sources": [source],
                                "clinical_feature_set": feature_set,
                                "fusion": fusion,
                            }
                            suffix = stable_hash(identity, length=8)
                            readable = slug(
                                f"{target}-{source}-{feature_set}-{fusion}",
                                max_length=71,
                            )
                            exp_id = f"{readable}-{suffix}"
                            if exp_id in existing_ids:
                                # This should be practically unreachable, but keep
                                # generation deterministic and collision-safe.
                                suffix = stable_hash(identity, length=12)
                                readable = slug(
                                    f"{target}-{source}-{feature_set}-{fusion}",
                                    max_length=67,
                                )
                                exp_id = f"{readable}-{suffix}"

                            spec = self.targets_registry.get(target, {})
                            exp = {
                                "id": exp_id,
                                "target": target,
                                "image_sources": [source],
                                "clinical_feature_set": feature_set,
                                "fusion": fusion,
                                # Controls belong to the late-fusion experiment so
                                # image-only/clinical-only arms are produced once.
                                "include_controls": fusion == "late_average",
                            }
                            if spec.get("categories"):
                                exp["categories"] = [str(x) for x in spec["categories"]]
                            if spec.get("true_class") is not None:
                                exp["positive_class"] = str(spec["true_class"])
                            self.config["experiments"].append(exp)
                            existing_ids.add(exp_id)
                            existing_keys.add(semantic_key)
                            added += 1
            self._refresh_experiments()
            win.destroy()
            messagebox.showinfo("Grid created", f"Added {added} experiments; skipped {skipped} existing combination(s).")

        buttons = ttk.Frame(win)
        buttons.grid(row=2, column=0, columnspan=4, pady=8)
        ttk.Button(buttons, text="Preview Count", command=preview).pack(side="left", padx=4)
        ttk.Button(buttons, text="Generate", command=generate).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="left", padx=4)

    # ---------------- Run ----------------
    def _ensure_project_file(self, selected_ids: list[str] | None = None) -> Path:
        self._sync_config_from_ui()
        errors = validate_project(self.config)
        if errors:
            raise ValueError("\n".join(errors))
        output = resolve_output_root(self.config, SCRIPT_DIR)
        projects = output / "projects"
        projects.mkdir(parents=True, exist_ok=True)
        cfg = deepcopy(self.config)
        if selected_ids is not None:
            cfg["experiments"] = [exp for exp in cfg["experiments"] if exp["id"] in set(selected_ids)]
        path = projects / f"{slug(cfg['project']['name'])}__active.yaml"
        save_project(path, cfg)
        return path

    def run_selected(self, validate_only: bool) -> None:
        selected = list(self.experiments_tree.selection())
        if not selected:
            messagebox.showerror("No experiments selected", "Select one or more experiments in the queue.")
            return
        self._launch_runner(selected, validate_only)

    def run_all(self) -> None:
        if not self.config["experiments"]:
            messagebox.showerror("Empty queue", "Add at least one experiment.")
            return
        self._launch_runner(None, False)

    def _launch_runner(self, selected_ids: list[str] | None, validate_only: bool) -> None:
        try:
            project_file = self._ensure_project_file(selected_ids)
        except Exception as exc:
            messagebox.showerror("Project validation failed", str(exc))
            return
        output = resolve_output_root(self.config, SCRIPT_DIR)
        launcher_log = output / "launcher.log"
        output.mkdir(parents=True, exist_ok=True)
        backend = self.execution_backend.get().strip().lower()
        if backend == "wsl":
            distro = self.wsl_distro.get().strip() or "Ubuntu-22.04"
            runtime_cfg = convert_project_paths_for_wsl(self.config, distro)
            if selected_ids is not None:
                runtime_cfg["experiments"] = [
                    exp for exp in runtime_cfg["experiments"] if exp["id"] in set(selected_ids)
                ]
            runtime_cfg["project"]["output_root"] = windows_path_to_wsl(str(output), distro)
            runtime_path = output / "projects" / f"{slug(runtime_cfg['project']['name'])}__active_wsl.yaml"
            save_project(runtime_path, runtime_cfg)
            command = [
                "wsl.exe", "-d", distro, "--",
                self.wsl_python.get().strip() or "python3",
                windows_path_to_wsl(str(RUNNER), distro),
                windows_path_to_wsl(str(runtime_path), distro),
            ]
        else:
            command = [sys.executable, str(RUNNER), str(project_file)]
        if validate_only:
            command.append("--validate-only")
        creationflags = 0
        kwargs: dict[str, Any] = {"cwd": str(SCRIPT_DIR)}
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            kwargs["creationflags"] = creationflags
        else:
            kwargs["start_new_session"] = True
        handle = launcher_log.open("a", encoding="utf-8")
        self.runner_process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, **kwargs)
        self.progress_text.set("Validation started" if validate_only else "Runner started / resumable")
        self._append_gui_log("Launched: " + " ".join(command))

    def aggregate_reports(self) -> None:
        try:
            output = Path(self.output_root.get())
            summary, failed = aggregate_experiment_outputs(output)
            self._refresh_status()
            messagebox.showinfo("Reports aggregated", f"Summary:\n{summary}\n\nFailures:\n{failed}")
        except Exception as exc:
            messagebox.showerror("Aggregation failed", str(exc))

    def open_output_folder(self) -> None:
        path = Path(self.output_root.get())
        path.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Could not open folder", str(exc))

    def _poll_progress(self) -> None:
        try:
            output = Path(self.output_root.get())
            progress_path = output / "project_progress.json"
            if progress_path.exists():
                payload = json.loads(progress_path.read_text(encoding="utf-8"))
                self._display_progress(payload)
            self._tail_latest_logs(output)
            self._refresh_status()
        except Exception:
            pass
        finally:
            self.root.after(1000, self._poll_progress)

    def _display_progress(self, payload: dict[str, Any]) -> None:
        status = payload.get("status", payload.get("event", "running"))
        exp_index = int(payload.get("experiment_index", 0) or 0)
        exp_total = int(payload.get("experiment_total", len(self.config["experiments"]) or 1) or 1)
        if payload.get("event") in {"project_complete"}:
            self.project_progress_value.set(100)
            self.current_progress_value.set(100)
            self.progress_text.set(str(status))
            self.current_text.set(
                f"Project complete. Failed experiments: {payload.get('failed_experiments', 0)}"
            )
            return
        self.project_progress_value.set(min(100, max(0, (max(0, exp_index - 1) / exp_total) * 100)))
        epoch = int(payload.get("epoch", 0) or 0)
        epochs = int(payload.get("epochs", 1) or 1)
        fold = int(payload.get("fold", 0) or 0)
        folds = int(payload.get("folds", 5) or 5)
        arm_index = int(payload.get("arm_index", 1) or 1)
        arm_total = int(payload.get("arm_total", 3) or 3)
        unit_progress = ((arm_index - 1) * folds + fold + (epoch / max(1, epochs))) / max(1, arm_total * folds)
        self.current_progress_value.set(min(100, max(0, unit_progress * 100)))
        self.progress_text.set(str(status))
        self.current_text.set(
            f"Experiment {exp_index}/{exp_total}: {payload.get('experiment', '')} | "
            f"arm={payload.get('arm', '')} | fold={fold + 1}/{folds} | epoch={epoch}/{epochs} | "
            f"best val loss={payload.get('best_validation_loss', '')}"
        )

    def _tail_latest_logs(self, output: Path) -> None:
        logs = sorted(output.glob("*__cfg-*/run.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not logs:
            launcher = output / "launcher.log"
            logs = [launcher] if launcher.exists() else []
        for path in logs[:2]:
            offset = self.last_log_offsets.get(path, 0)
            size = path.stat().st_size
            if size < offset:
                offset = 0
            if size > offset:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(offset)
                    text = handle.read()
                    self.last_log_offsets[path] = handle.tell()
                if text:
                    self.log_text.insert("end", text)
                    self.log_text.see("end")

    def _refresh_status(self) -> None:
        output = Path(self.output_root.get())
        existing = {item: self.status_tree.item(item) for item in self.status_tree.get_children()}
        found: set[str] = set()
        for manifest in output.glob("*__cfg-*/manifest.json"):
            folder = manifest.parent
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except Exception:
                continue
            exp_id = str(data.get("experiment_id", folder.name))
            found.add(folder.name)
            target = ""
            n = ""
            auc = ""
            metrics_path = folder / "metrics.json"
            if metrics_path.exists():
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    target = metrics.get("experiment", {}).get("target", "")
                    n = metrics.get("cohort", {}).get("final_paired_n", "")
                    arms = metrics.get("arms", {})
                    preferred = arms.get("fused") or arms.get("late_average") or {}
                    value = preferred.get("aggregate", {}).get("roc_auc")
                    auc = "" if value is None else f"{float(value):.3f}"
                except Exception:
                    pass
            values = (data.get("status", ""), target, n, auc, str(folder))
            if folder.name in existing:
                self.status_tree.item(folder.name, text=exp_id, values=values)
            else:
                self.status_tree.insert("", "end", iid=folder.name, text=exp_id, values=values)
        for item in list(existing):
            if item not in found:
                self.status_tree.delete(item)

    # ---------------- Refresh helpers ----------------
    def _refresh_all(self) -> None:
        self._refresh_sources()
        self._refresh_feature_sets()
        self._refresh_experiments()
        self._refresh_status()

    def _refresh_sources(self) -> None:
        for item in self.sources_tree.get_children():
            self.sources_tree.delete(item)
        for source_id, spec in sorted(self.config["image_sources"].items()):
            self.sources_tree.insert(
                "", "end", iid=source_id,
                values=(spec.get("level"), spec.get("extractor"), spec.get("aggregation"), spec.get("feature_dir")),
            )
        current = self._selected_source_ids()
        self.exp_sources_list.delete(0, "end")
        for source_id in sorted(self.config["image_sources"]):
            self.exp_sources_list.insert("end", source_id)
            if source_id in current:
                self.exp_sources_list.selection_set(self.exp_sources_list.size() - 1)

    def _refresh_feature_sets(self) -> None:
        for item in self.feature_sets_tree.get_children():
            self.feature_sets_tree.delete(item)
        for set_id, spec in sorted(self.config["clinical_feature_sets"].items()):
            self.feature_sets_tree.insert(
                "", "end", iid=set_id,
                values=(len(spec.get("features", [])), spec.get("target", ""), spec.get("source_file", "")),
            )
        values = sorted(self.config["clinical_feature_sets"])
        self.exp_feature_combo["values"] = values
        if values and self.experiment_feature_set.get() not in values:
            self.experiment_feature_set.set(values[0])
        elif not values:
            self.experiment_feature_set.set("")

    def _refresh_experiments(self) -> None:
        selected = set(self.experiments_tree.selection())
        for item in self.experiments_tree.get_children():
            self.experiments_tree.delete(item)
        for exp in self.config["experiments"]:
            self.experiments_tree.insert(
                "", "end", iid=exp["id"], text=exp["id"],
                values=(
                    exp.get("target", ""),
                    ";".join(exp.get("image_sources", [])),
                    exp.get("clinical_feature_set", ""),
                    exp.get("fusion", ""),
                    "queued",
                ),
            )
            if exp["id"] in selected:
                self.experiments_tree.selection_add(exp["id"])

    def _append_gui_log(self, text: str) -> None:
        self.log_text.insert("end", f"[GUI] {text}\n")
        self.log_text.see("end")


def np_product(values: list[int]) -> int:
    total = 1
    for value in values:
        total *= value
    return total


def main() -> None:
    root = tk.Tk()
    HAEOSMultimodalGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
