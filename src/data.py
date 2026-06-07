import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class DataBundle:
    ae_train_loader: DataLoader
    ae_val_loader: DataLoader
    ae_test_loader: DataLoader
    clf_train_loader: DataLoader
    clf_val_loader: DataLoader
    clf_test_loader: DataLoader
    ae_eval_transform: transforms.Compose
    clf_train_transform: transforms.Compose
    class_names: List[str]
    class_to_idx: Dict[str, int]
    dataset_dir: Path
    total_images: int
    train_size: int
    val_size: int
    test_size: int
    train_samples: List[Tuple[Path, int]]
    val_samples: List[Tuple[Path, int]]
    test_samples: List[Tuple[Path, int]]


def download_kaggle_dataset(config) -> Path:
    if config.sumber_dataset != "kaggle":
        raise RuntimeError(
            "download_kaggle_dataset() terpanggil padahal SUMBER_DATASET bukan kaggle."
        )

    if not config.allow_kaggle_download:
        raise RuntimeError(
            "Download Kaggle diblokir. Set ALLOW_KAGGLE_DOWNLOAD=true jika diperlukan."
        )

    try:
        import kagglehub
    except ImportError as error:
        raise ImportError(
            "Package kagglehub belum terinstall. Jalankan: pip install kagglehub"
        ) from error

    config.resolved_kaggle_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(config.resolved_kaggle_cache_dir)

    print(f"Mengunduh dataset Kaggle: {config.kaggle_dataset}")
    print(f"Cache KaggleHub        : {config.resolved_kaggle_cache_dir}")

    dataset_path = kagglehub.dataset_download(config.kaggle_dataset)
    return Path(dataset_path)


def folder_contains_images(folder: Path) -> bool:
    return any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in folder.iterdir()
    )


def find_class_folder(base_dir: str | Path) -> Path:
    base_dir = Path(base_dir)

    if not base_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {base_dir}")

    direct_class_dirs = [
        child
        for child in base_dir.iterdir()
        if child.is_dir() and not child.name.startswith(".") and folder_contains_images(child)
    ]
    if len(direct_class_dirs) >= 2:
        return base_dir

    for root, dirs, files in os.walk(base_dir):
        root_path = Path(root)
        class_dirs = []

        for dirname in sorted(dirs):
            class_path = root_path / dirname
            if folder_contains_images(class_path):
                class_dirs.append(dirname)

        root_has_images = any(
            Path(filename).suffix.lower() in IMAGE_EXTENSIONS for filename in files
        )

        if len(class_dirs) >= 2 and not root_has_images:
            return root_path

    raise ValueError(
        "Tidak ditemukan struktur dataset klasifikasi gambar.\n"
        f"Folder yang diperiksa: {base_dir}\n"
        "Struktur yang diharapkan: satu sub-folder untuk setiap kelas.\n"
        "Contoh: ./dataset/banana_ripeness/ripe/*.jpg"
    )


def load_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB")


class ImageFolderDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        max_per_class: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.samples: List[Tuple[Path, int]] = []

        self.class_names = sorted(
            folder.name
            for folder in self.root_dir.iterdir()
            if folder.is_dir() and not folder.name.startswith(".")
        )

        if not self.class_names:
            raise ValueError(f"Tidak ditemukan sub-folder kelas pada: {self.root_dir}")

        self.class_to_idx = {
            class_name: idx for idx, class_name in enumerate(self.class_names)
        }

        rng = random.Random(seed)

        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            image_paths = [
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]

            rng.shuffle(image_paths)

            if max_per_class is not None:
                image_paths = image_paths[:max_per_class]

            label = self.class_to_idx[class_name]
            self.samples.extend((path, label) for path in image_paths)

        if not self.samples:
            raise ValueError(f"Tidak ditemukan file gambar pada: {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = load_image(image_path)
        return image, label


class ImagePathDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform,
        return_path: bool = False,
    ) -> None:
        self.samples = [(Path(path), label) for path, label in samples]
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = load_image(image_path)

        if self.transform is not None:
            image = self.transform(image)

        if self.return_path:
            return image, label, str(image_path)

        return image, label


def build_transforms(image_size: int, augment_train: bool = True):
    classifier_augmentation_steps = []
    if augment_train:
        classifier_augmentation_steps = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
            ),
        ]

    ae_train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    ae_eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    clf_train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            *classifier_augmentation_steps,
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    clf_eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return ae_train_transform, ae_eval_transform, clf_train_transform, clf_eval_transform


def get_dataset_dir(config) -> Path:
    if config.sumber_dataset == "folder_lokal":
        base_dir = config.dataset_path
        print("Mode dataset        : folder_lokal")
        print(f"Dataset aktif       : {config.dataset_name}")
        print(f"Path dataset lokal  : {base_dir}")
    elif config.sumber_dataset == "kaggle":
        base_dir = download_kaggle_dataset(config)
        print("Mode dataset        : kaggle")
        print(f"Path dataset Kaggle : {base_dir}")
    else:
        raise ValueError("SUMBER_DATASET harus 'folder_lokal' atau 'kaggle'.")

    class_folder = find_class_folder(base_dir)
    print(f"Folder kelas terbaca: {class_folder}")
    return class_folder


def subset_to_samples(subset) -> List[Tuple[Path, int]]:
    return [subset.dataset.samples[index] for index in subset.indices]


def create_loader(
    samples: List[Tuple[Path, int]],
    transform,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    return_path: bool = False,
) -> DataLoader:
    dataset = ImagePathDataset(
        samples=samples,
        transform=transform,
        return_path=return_path,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def collect_samples_from_directory(
    root_dir: str | Path,
    class_to_idx: Dict[str, int],
) -> List[Tuple[Path, int]]:
    root_dir = Path(root_dir)
    samples: List[Tuple[Path, int]] = []

    if not root_dir.exists():
        return samples

    for class_name, label in class_to_idx.items():
        class_dir = root_dir / class_name
        if not class_dir.exists():
            continue

        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, label))

    return samples


def build_classifier_train_loader_with_synthetic(
    config,
    data: DataBundle,
    synthetic_root: str | Path,
) -> Tuple[DataLoader, int]:
    synthetic_samples = collect_samples_from_directory(
        root_dir=synthetic_root,
        class_to_idx=data.class_to_idx,
    )
    combined_samples = list(data.train_samples) + synthetic_samples

    loader = create_loader(
        samples=combined_samples,
        transform=data.clf_train_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
    )
    return loader, len(synthetic_samples)


def create_analysis_loader(
    samples: List[Tuple[Path, int]],
    transform,
    batch_size: int,
    num_workers: int,
    return_path: bool = False,
) -> DataLoader:
    return create_loader(
        samples=samples,
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        return_path=return_path,
    )


def prepare_data(config) -> DataBundle:
    dataset_dir = get_dataset_dir(config)

    full_dataset = ImageFolderDataset(
        root_dir=dataset_dir,
        max_per_class=config.max_per_class,
        seed=config.seed,
    )

    total_images = len(full_dataset)
    train_size = int(total_images * config.train_ratio)
    val_size = int(total_images * config.val_ratio)
    test_size = total_images - train_size - val_size

    if min(train_size, val_size, test_size) <= 0:
        raise ValueError(
            "Jumlah data terlalu kecil untuk split train/val/test. "
            "Kurangi rasio split atau tambahkan gambar."
        )

    generator = torch.Generator().manual_seed(config.seed)
    train_raw, val_raw, test_raw = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator,
    )

    train_samples = subset_to_samples(train_raw)
    val_samples = subset_to_samples(val_raw)
    test_samples = subset_to_samples(test_raw)

    (
        ae_train_transform,
        ae_eval_transform,
        clf_train_transform,
        clf_eval_transform,
    ) = build_transforms(
        image_size=config.image_size,
        augment_train=config.augment_train,
    )

    if config.ae_augment_train:
        ae_train_transform = transforms.Compose(
            [
                transforms.Resize((config.image_size, config.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )

    ae_train_loader = create_loader(
        samples=train_samples,
        transform=ae_train_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
    )
    ae_val_loader = create_loader(
        samples=val_samples,
        transform=ae_eval_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
    )
    ae_test_loader = create_loader(
        samples=test_samples,
        transform=ae_eval_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
    )

    clf_train_loader = create_loader(
        samples=train_samples,
        transform=clf_train_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
    )
    clf_val_loader = create_loader(
        samples=val_samples,
        transform=clf_eval_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
    )
    clf_test_loader = create_loader(
        samples=test_samples,
        transform=clf_eval_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
    )

    return DataBundle(
        ae_train_loader=ae_train_loader,
        ae_val_loader=ae_val_loader,
        ae_test_loader=ae_test_loader,
        clf_train_loader=clf_train_loader,
        clf_val_loader=clf_val_loader,
        clf_test_loader=clf_test_loader,
        ae_eval_transform=ae_eval_transform,
        clf_train_transform=clf_train_transform,
        class_names=full_dataset.class_names,
        class_to_idx=full_dataset.class_to_idx,
        dataset_dir=dataset_dir,
        total_images=total_images,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
    )
