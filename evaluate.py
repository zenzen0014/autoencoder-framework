import json

from config import CONFIG
from src.autoencoder_engine import load_autoencoder_checkpoint
from src.data import IMAGE_EXTENSIONS, create_analysis_loader, prepare_data
from src.evaluation import (
    calculate_accuracy,
    collect_predictions,
    load_checkpoint,
    make_classification_report,
    make_confusion_matrix,
)
from src.models import build_autoencoder, build_model
from src.synthetic import (
    build_latent_space_metrics,
    collect_reconstruction_batches,
    collect_synthetic_feature_distances,
    encode_loader,
    project_latent_space,
    summarize_feature_metrics,
    save_feature_metrics_json,
)
from src.utils import get_device, print_section, set_seed
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_error_distribution,
    plot_latent_space_distribution,
    plot_reconstruction_gallery,
)


def main() -> None:
    CONFIG.validate()
    set_seed(CONFIG.seed)

    output_dir = CONFIG.resolved_output_dir
    ae_checkpoint_path = output_dir / CONFIG.ae_model_filename
    classifier_checkpoint_path = output_dir / CONFIG.model_filename
    synthetic_root = CONFIG.synthetic_output_dir

    if not ae_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model AE belum ditemukan: {ae_checkpoint_path}. Jalankan train.py terlebih dahulu."
        )

    if not classifier_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model classifier belum ditemukan: {classifier_checkpoint_path}. Jalankan train.py terlebih dahulu."
        )

    if not synthetic_root.exists():
        raise FileNotFoundError(
            f"Folder gambar sintetis belum ditemukan: {synthetic_root}. Jalankan train.py terlebih dahulu."
        )

    device = get_device(CONFIG.device)

    print_section("1. Menyiapkan Dataset")
    data = prepare_data(CONFIG)
    print(f"Folder dataset : {data.dataset_dir}")
    print(f"Nama kelas     : {data.class_names}")
    print(f"Jumlah test    : {data.test_size}")

    print_section("2. Memuat Autoencoder dan Classifier")
    autoencoder = build_autoencoder(CONFIG, num_classes=len(data.class_names)).to(device)
    classifier = build_model(
        model_name=CONFIG.model_name,
        num_classes=len(data.class_names),
        dropout=CONFIG.dropout,
        pretrained=False,
        freeze_backbone=False,
        input_channels=CONFIG.image_channels,
    ).to(device)

    ae_checkpoint = load_autoencoder_checkpoint(autoencoder, ae_checkpoint_path, device)
    clf_checkpoint = load_checkpoint(classifier, classifier_checkpoint_path, device)

    print(f"Autoencoder dimuat dari : {ae_checkpoint_path}")
    print(f"Best val loss AE        : {ae_checkpoint['best_val_loss']:.6f}")
    print(f"Classifier dimuat dari  : {classifier_checkpoint_path}")
    print(f"Best val acc classifier : {clf_checkpoint['best_val_accuracy']:.2f}%")

    print_section("3. Evaluasi Classifier")
    labels, predictions = collect_predictions(classifier, data.clf_test_loader, device)
    test_accuracy = calculate_accuracy(labels, predictions)
    report = make_classification_report(labels, predictions, data.class_names)
    cm = make_confusion_matrix(labels, predictions)

    report_path = output_dir / "test_report.txt"
    cm_path = output_dir / "confusion_matrix_test.png"
    report_path.write_text(
        f"Test Accuracy: {test_accuracy:.2f}%\n\n{report}",
        encoding="utf-8",
    )

    plot_confusion_matrix(
        cm=cm,
        class_names=data.class_names,
        title="Confusion Matrix - Test Set",
        output_path=cm_path,
    )

    print(f"Test accuracy: {test_accuracy:.2f}%")

    print_section("4. Evaluasi Latent Space")
    synthetic_samples = []
    for class_name, label in data.class_to_idx.items():
        class_dir = synthetic_root / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                synthetic_samples.append((path, label))

    test_analysis_loader = create_analysis_loader(
        samples=data.test_samples,
        transform=data.ae_eval_transform,
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers,
    )
    synthetic_analysis_loader = create_analysis_loader(
        samples=synthetic_samples,
        transform=data.ae_eval_transform,
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers,
    )

    real_test_latents, real_test_labels = encode_loader(
        autoencoder,
        test_analysis_loader,
        device,
    )
    synthetic_latents, synthetic_labels = encode_loader(
        autoencoder,
        synthetic_analysis_loader,
        device,
    )

    (
        real_projection,
        real_projection_labels,
        synthetic_projection,
        synthetic_projection_labels,
        explained_variance,
    ) = project_latent_space(
        real_latents=real_test_latents,
        real_labels=real_test_labels,
        synthetic_latents=synthetic_latents,
        synthetic_labels=synthetic_labels,
        max_points=CONFIG.latent_vis_max_points,
        seed=CONFIG.seed,
    )

    latent_metrics = build_latent_space_metrics(
        real_latents=real_test_latents,
        real_labels=real_test_labels,
        synthetic_latents=synthetic_latents,
        synthetic_labels=synthetic_labels,
        class_names=data.class_names,
    )
    latent_metrics["pca_explained_variance"] = explained_variance

    latent_plot_path = output_dir / "latent_space_distribution.png"
    latent_metrics_path = output_dir / "latent_space_metrics.json"

    plot_latent_space_distribution(
        real_projection=real_projection,
        real_labels=real_projection_labels,
        synthetic_projection=synthetic_projection,
        synthetic_labels=synthetic_projection_labels,
        class_names=data.class_names,
        explained_variance=explained_variance,
        output_path=latent_plot_path,
    )
    latent_metrics_path.write_text(json.dumps(latent_metrics, indent=4), encoding="utf-8")

    print_section("5. Feature Error Analysis")
    reconstruction_data = collect_reconstruction_batches(
        model=autoencoder,
        data_loader=test_analysis_loader,
        device=device,
        preview_count=CONFIG.reconstruction_preview_count,
    )
    synthetic_feature_distance = collect_synthetic_feature_distances(
        model=autoencoder,
        data_loader=synthetic_analysis_loader,
        real_latents_by_class=reconstruction_data["real_latents_by_class"],
        device=device,
    )

    feature_metrics = summarize_feature_metrics(
        reconstruction_pixel_mse=reconstruction_data["reconstruction_pixel_mse"],
        reconstruction_feature_distance=reconstruction_data["reconstruction_feature_distance"],
        synthetic_feature_distance=synthetic_feature_distance,
        class_stats=latent_metrics["per_class"],
        class_names=data.class_names,
    )
    feature_metrics_path = output_dir / "feature_error_metrics.json"
    feature_plot_path = output_dir / "feature_error_distribution.png"
    reconstruction_plot_path = output_dir / "reconstruction_gallery.png"

    save_feature_metrics_json(feature_metrics, feature_metrics_path)
    plot_feature_error_distribution(
        reconstruction_pixel_mse=reconstruction_data["reconstruction_pixel_mse"],
        reconstruction_feature_distance=reconstruction_data["reconstruction_feature_distance"],
        synthetic_feature_distance=synthetic_feature_distance,
        output_path=feature_plot_path,
    )
    plot_reconstruction_gallery(
        original_images=reconstruction_data["preview_images"],
        reconstructed_images=reconstruction_data["preview_recons"],
        labels=reconstruction_data["preview_labels"],
        class_names=data.class_names,
        output_path=reconstruction_plot_path,
    )

    print_section("6. Output Evaluasi")
    print(f"Report              : {report_path}")
    print(f"Confusion matrix    : {cm_path}")
    print(f"Latent metrics      : {latent_metrics_path}")
    print(f"Feature error       : {feature_metrics_path}")
    print(f"Reconstruction plot : {reconstruction_plot_path}")


if __name__ == "__main__":
    main()
