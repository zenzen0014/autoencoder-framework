from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
import os


PROJECT_DIR = Path(__file__).resolve().parent
ENV_PATH = PROJECT_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


def get_str(key: str, default: str) -> str:
    return os.getenv(key, default).strip()


def get_optional_str(key: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(key)
    if value is None or value.strip() == "" or value.lower() in {"none", "null"}:
        return default
    return value.strip()


def get_int(key: str, default: int) -> int:
    return int(os.getenv(key, default))


def get_optional_int(key: str, default: Optional[int] = None) -> Optional[int]:
    value = os.getenv(key)
    if value is None or value.strip() == "" or value.lower() in {"none", "null"}:
        return default
    return int(value)


def get_float(key: str, default: float) -> float:
    return float(os.getenv(key, default))


def get_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default

    value = value.strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False

    raise ValueError(
        f"Nilai boolean untuk {key} tidak valid: {value}. "
        "Gunakan true/false, 1/0, atau yes/no."
    )


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_DIR / path).resolve()


@dataclass
class Config:
    # 1. DATASET
    sumber_dataset: str = get_str("SUMBER_DATASET", "folder_lokal").lower()
    dataset_root: str = get_str("DATASET_ROOT", "./dataset")
    dataset_name: str = get_str("DATASET_NAME", "banana_ripeness")
    folder_lokal: Optional[str] = get_optional_str("FOLDER_LOKAL", None)
    kaggle_dataset: str = get_str(
        "KAGGLE_DATASET",
        "barkataliarbab/banana-ripeness-classification-classification",
    )
    kaggle_cache_dir: str = get_str("KAGGLE_CACHE_DIR", "./dataset/_kaggle_cache")
    allow_kaggle_download: bool = get_bool("ALLOW_KAGGLE_DOWNLOAD", False)
    max_per_class: Optional[int] = get_optional_int("MAX_PER_CLASS", 400)
    train_ratio: float = get_float("TRAIN_RATIO", 0.70)
    val_ratio: float = get_float("VAL_RATIO", 0.15)
    test_ratio: float = get_float("TEST_RATIO", 0.15)

    # 2. PREPROCESSING GAMBAR
    image_size: int = get_int("IMAGE_SIZE", 224)
    augment_train: bool = get_bool("AUGMENT_TRAIN", True)
    image_channels: int = get_int("IMAGE_CHANNELS", 3)

    # 3. TRAINING CLASSIFIER
    batch_size: int = get_int("BATCH_SIZE", 32)
    epochs: int = get_int("EPOCHS", 30)
    learning_rate: float = get_float("LEARNING_RATE", 0.001)
    weight_decay: float = get_float("WEIGHT_DECAY", 0.0)
    num_workers: int = get_int("NUM_WORKERS", 2)
    device: str = get_str("DEVICE", "auto")

    early_stopping: bool = get_bool("EARLY_STOPPING", True)
    early_stopping_patience: int = get_int("EARLY_STOPPING_PATIENCE", 5)
    early_stopping_min_delta: float = get_float("EARLY_STOPPING_MIN_DELTA", 0.001)
    early_stopping_monitor: str = get_str("EARLY_STOPPING_MONITOR", "val_loss")

    # 4. DOWNSTREAM CLASSIFIER
    model_name: str = get_str("MODEL_NAME", "simple_cnn")
    pretrained: bool = get_bool("PRETRAINED", False)
    freeze_backbone: bool = get_bool("FREEZE_BACKBONE", False)
    dropout: float = get_float("DROPOUT", 0.5)

    # 5. AUTOENCODER
    ae_epochs: int = get_int("AE_EPOCHS", 25)
    ae_learning_rate: float = get_float("AE_LEARNING_RATE", 0.001)
    ae_weight_decay: float = get_float("AE_WEIGHT_DECAY", 0.0)
    ae_latent_dim: int = get_int("AE_LATENT_DIM", 256)
    ae_base_channels: int = get_int("AE_BASE_CHANNELS", 32)
    ae_class_embedding_dim: int = get_int("AE_CLASS_EMBEDDING_DIM", 64)
    ae_model_filename: str = get_str("AE_MODEL_FILENAME", "best_autoencoder.pth")
    ae_augment_train: bool = get_bool("AE_AUGMENT_TRAIN", False)
    ae_loss_l1_weight: float = get_float("AE_LOSS_L1_WEIGHT", 0.70)
    ae_loss_mse_weight: float = get_float("AE_LOSS_MSE_WEIGHT", 0.20)
    ae_loss_edge_weight: float = get_float("AE_LOSS_EDGE_WEIGHT", 0.10)

    # 6. GENERASI DATASET SINTETIS
    generated_images_per_class: int = get_int("GENERATED_IMAGES_PER_CLASS", 100)
    synthetic_noise_scale: float = get_float("SYNTHETIC_NOISE_SCALE", 0.08)
    synthetic_output_dirname: str = get_str(
        "SYNTHETIC_OUTPUT_DIRNAME",
        "generate_sinthetis_image",
    )
    latent_vis_max_points: int = get_int("LATENT_VIS_MAX_POINTS", 1500)
    reconstruction_preview_count: int = get_int("RECONSTRUCTION_PREVIEW_COUNT", 8)

    # 7. OUTPUT
    output_dir: str = get_str("OUTPUT_DIR", "outputs")
    model_filename: str = get_str("MODEL_FILENAME", "best_model.pth")
    seed: int = get_int("SEED", 42)

    @property
    def dataset_path(self) -> Path:
        if self.folder_lokal:
            return resolve_project_path(self.folder_lokal)
        return resolve_project_path(Path(self.dataset_root) / self.dataset_name)

    @property
    def resolved_output_dir(self) -> Path:
        return resolve_project_path(self.output_dir)

    @property
    def resolved_kaggle_cache_dir(self) -> Path:
        return resolve_project_path(self.kaggle_cache_dir)

    @property
    def synthetic_output_dir(self) -> Path:
        return self.resolved_output_dir / self.synthetic_output_dirname

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> dict:
        return {
            "dataset_path": str(self.dataset_path),
            "output_dir": str(self.resolved_output_dir),
            "synthetic_output_dir": str(self.synthetic_output_dir),
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "image_size": self.image_size,
            "batch_size": self.batch_size,
            "epochs_classifier": self.epochs,
            "epochs_autoencoder": self.ae_epochs,
            "ae_latent_dim": self.ae_latent_dim,
            "ae_base_channels": self.ae_base_channels,
            "ae_augment_train": self.ae_augment_train,
            "ae_loss_l1_weight": self.ae_loss_l1_weight,
            "ae_loss_mse_weight": self.ae_loss_mse_weight,
            "ae_loss_edge_weight": self.ae_loss_edge_weight,
            "generated_images_per_class": self.generated_images_per_class,
            "device": self.device,
            "seed": self.seed,
        }

    def validate(self) -> None:
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                "TRAIN_RATIO + VAL_RATIO + TEST_RATIO harus sama dengan 1.0"
            )

        if self.sumber_dataset not in {"folder_lokal", "kaggle"}:
            raise ValueError("SUMBER_DATASET harus 'folder_lokal' atau 'kaggle'.")

        if self.sumber_dataset == "folder_lokal" and not self.dataset_path.exists():
            raise FileNotFoundError(
                "Dataset lokal tidak ditemukan.\n"
                f"Path yang dibaca: {self.dataset_path}\n"
                "Solusi: ubah DATASET_ROOT/DATASET_NAME atau FOLDER_LOKAL di .env."
            )

        if self.sumber_dataset == "kaggle" and not self.allow_kaggle_download:
            raise RuntimeError(
                "SUMBER_DATASET=kaggle, tetapi ALLOW_KAGGLE_DOWNLOAD=false.\n"
                "Ubah SUMBER_DATASET=folder_lokal atau set ALLOW_KAGGLE_DOWNLOAD=true."
            )

        if self.model_name not in {
            "simple_cnn",
            "resnet18",
            "mobilenet_v3_small",
            "efficientnet_b0",
        }:
            raise ValueError(f"MODEL_NAME '{self.model_name}' belum tersedia.")

        if self.image_size % 16 != 0:
            raise ValueError(
                "IMAGE_SIZE harus habis dibagi 16 agar decoder autoencoder "
                "bisa merekonstruksi ukuran gambar dengan stabil."
            )

        if self.generated_images_per_class <= 0:
            raise ValueError("GENERATED_IMAGES_PER_CLASS harus lebih besar dari 0.")

        if self.ae_latent_dim <= 0:
            raise ValueError("AE_LATENT_DIM harus lebih besar dari 0.")

        total_reconstruction_weight = (
            self.ae_loss_l1_weight
            + self.ae_loss_mse_weight
            + self.ae_loss_edge_weight
        )
        if total_reconstruction_weight <= 0:
            raise ValueError(
                "Total bobot AE_LOSS_L1_WEIGHT + AE_LOSS_MSE_WEIGHT + "
                "AE_LOSS_EDGE_WEIGHT harus lebih besar dari 0."
            )


CONFIG = Config()
