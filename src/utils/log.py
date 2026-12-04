import csv
import os
import tempfile
from src.utils.performance import PERFORMANCE_FIELDS
from typing import Dict, Iterable, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
DEFAULT_LOG_FILE = os.path.join(DEFAULT_LOG_DIR, "final_results_v2.csv")
Logger = None

PARAM_FILTER = [
    "model_id",
    "data",
    "data_path",
    "model",
    "dataset_id",
    "use_entity_id_embedding",
    "use_dataset_id_embedding",
    "target",
    "features",
    "data_preprocess_mode",
    "freq",
    "seq_len",
    "label_len",
    "pred_len",
    "d_model",
    "n_heads",
    "e_layers",
    "d_layers",
    "patch_len",
    "stride",
    "dropout",
    "layer_dropout",
    "batch_size",
    "learning_rate",
    "cycle",
    "cycle_mode",
    "fg_ablation", "fg_calendar", "fg_calendar_width", "fg_cutoff_period", "fg_spectral_mixing", "fg_spectral_width",
    "fg_mlp_hidden", "fg_variable_mixing", "fg_normalize", "fg_norm_position", "fg_norm_method",
    "fg_mlp_depth", "fg_low_linear_skip", "fg_patch_pool",
    "fg_position_encoding", "fg_rope_base", "fg_attention_impl",
    "fg_tq_branch", "fg_tq_heads", "fg_tq_dropout",
    "hf_reference_lag", "hf_linear_skip", "hf_mode", "hf_period", "hf_harmonics", "hf_residual", "hf_component_weight", "wx_correction_mode", "wx_weather_checkpoint", "wx_freeze_weather", "wx_arch", "wx_columns", "wx_resolved_columns", "wx_base_checkpoint", "wx_freeze_base", "wx_hidden",
    "wx_correction_hidden", "wx_loss_weight", "wx_detach_weather", "wx_daily_period",
    "wx_correction_bound", "wx_physical_clip",
    "des",
]

DEFAULT_FIELDS = [
    "time",
    "setting",
    "test_mae",
    "test_mse",
    "test_rmse",
    "test_r2",
    "test_mape",
    "test_mspe",
    "test_smape",
    *PERFORMANCE_FIELDS,
    "metric_scope", "metric_scale",
    *PARAM_FILTER,
]


def init_csv_logger(arg_model, arg_data, params: Optional[Dict] = None, data_subdir: Optional[str] = None):
    global Logger
    if Logger is None:
        Logger = CSVLogger(
            fieldnames=DEFAULT_FIELDS,
            filename=DEFAULT_LOG_FILE,
            params=params,
        )
    else:
        Logger.params = params or {}


class CSVLogger:
    def __init__(
        self,
        fieldnames: Iterable[str],
        filename: Optional[str] = None,
        model: str = "model",
        data: str = "data",
        log_dir: str = DEFAULT_LOG_DIR,
        params: Optional[Dict] = None,
        params_per_line: int = 10,
    ):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        self.log_path = filename or DEFAULT_LOG_FILE
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        self.fieldnames = list(fieldnames)
        self.params = params or {}

        if os.path.exists(self.log_path) and os.path.getsize(self.log_path):
            with open(self.log_path, newline='') as f:
                reader = csv.DictReader(f)
                previous_fields = reader.fieldnames or []
                rows = list(reader)
            merged = previous_fields + [k for k in self.fieldnames if k not in previous_fields]
            self.fieldnames = merged
            if merged != previous_fields:
                # Extend existing logs atomically, retaining historical columns and rows.
                fd, temporary = tempfile.mkstemp(dir=os.path.dirname(self.log_path), suffix='.csv')
                try:
                    with os.fdopen(fd, 'w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=merged)
                        writer.writeheader()
                        writer.writerows(rows)
                    os.replace(temporary, self.log_path)
                finally:
                    if os.path.exists(temporary):
                        os.remove(temporary)
        if not os.path.exists(self.log_path) or not os.path.getsize(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: Dict, default: str = "") -> None:
        full_row = dict(self.params)
        full_row.update(row)
        to_write = {k: full_row.get(k, default) for k in self.fieldnames}
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(to_write)

    @property
    def path(self) -> str:
        return self.log_path
