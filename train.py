import json

import torch
import torch.nn as nn

from config import CONFIG
from src.autoencoder_engine import (
    build_reconstruction_loss,
    load_autoencoder_checkpoint,
    train_autoencoder,
)
from src.data import (
    build_classifier_train_loader_with_synthetic,
    create_analysis_loader,
    prepare_data,
)
from src.engine import train_model
from src.evaluation import (
    calculate_accuracy,
    collect_predictions,
    load_checkpoint,
    make_classification_report,
    make_confusion_matrix,
)
from src.model_graph import export_model_graph
from src.model_report import export_model_report
from src.models import build_autoencoder, build_model
from src.synthetic import (
    build_latent_space_metrics,
    collect_reconstruction_batches,
    collect_synthetic_feature_distances,
    compute_latent_statistics,
    encode_loader,
    generate_synthetic_images,
    project_latent_space,
    save_feature_metrics_json,
    save_latent_statistics_json,
    summarize_feature_metrics,
)
from src.utils import get_device, print_section, save_json, set_seed
from src.visualization import (
    plot_autoencoder_history,
    plot_confusion_matrix,
    plot_feature_error_distribution,
    plot_history,
    plot_latent_space_distribution,
    plot_reconstruction_gallery,
)


def save_latent_metrics_bundle(metrics, output_path) -> None:
    output_path.write_text(json.dumps(metrics, indent=4), encoding="utf-8")


def evaluate_classifier(model, test_loader, class_names, output_dir, device) -> dict:
    labels, predictions = collect_predictions(model, test_loader, device)
    test_accuracy = calculate_accuracy(labels, predictions)
    report = make_classification_report(labels, predictions, class_names)
    cm = make_confusion_matrix(labels, predictions)

    report_path = output_dir / "test_report.txt"
    cm_path = output_dir / "confusion_matrix_test.png"

    report_path.write_text(
        f"Test Accuracy: {test_accuracy:.2f}%\n\n{report}",
        encoding="utf-8",
    )

    plot_confusion_matrix(
        cm=cm,
        class_names=class_names,
        title="Confusion Matrix - Test Set",
        output_path=cm_path,
    )

    return {
        "test_accuracy": test_accuracy,
        "report": report,
        "report_path": report_path,
        "cm_path": cm_path,
    }


def main() -> None:
    CONFIG.validate()
    set_seed(CONFIG.seed)

    output_dir = CONFIG.resolved_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    autoencoder_assets_dir = output_dir / "autoencoder_assets"
    classifier_assets_dir = output_dir / "classifier_assets"

    device = get_device(CONFIG.device)

    print_section("1. Menyiapkan Dataset")
    data = prepare_data(CONFIG)

    print(f"Folder dataset : {data.dataset_dir}")
    print(f"Nama kelas     : {data.class_names}")
    print(f"Total gambar   : {data.total_images}")
    print(
        f"Distribusi     : "
        f"train={data.train_size}, val={data.val_size}, test={data.test_size}"
    )

    print_section("2. Training Autoencoder")
    autoencoder = build_autoencoder(CONFIG, num_classes=len(data.class_names)).to(device)

    export_model_report(model=autoencoder, output_dir=autoencoder_assets_dir)
    print("Graph autoencoder    : dilewati agar training notebook lebih stabil")

    ae_checkpoint_path = output_dir / CONFIG.ae_model_filename
    ae_criterion = build_reconstruction_loss(CONFIG)
    ae_optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
        lr=CONFIG.ae_learning_rate,
        weight_decay=CONFIG.ae_weight_decay,
    )

    print(
        "Loss AE                : "
        f"L1={CONFIG.ae_loss_l1_weight}, "
        f"MSE={CONFIG.ae_loss_mse_weight}, "
        f"EDGE={CONFIG.ae_loss_edge_weight}"
    )

    ae_history, best_val_loss = train_autoencoder(
        model=autoencoder,
        train_loader=data.ae_train_loader,
        val_loader=data.ae_val_loader,
        criterion=ae_criterion,
        optimizer=ae_optimizer,
        device=device,
        epochs=CONFIG.ae_epochs,
        save_path=ae_checkpoint_path,
        class_names=data.class_names,
        config=CONFIG,
    )

    ae_history_path = output_dir / "autoencoder_training_history.json"
    ae_curve_path = output_dir / "autoencoder_training_curve.png"
    save_json(ae_history, ae_history_path)
    plot_autoencoder_history(ae_history, ae_curve_path)

    ae_checkpoint = load_autoencoder_checkpoint(autoencoder, ae_checkpoint_path, device)
    print(f"Best validation loss AE: {ae_checkpoint['best_val_loss']:.6f}")

    print_section("3. Generate Dataset Sintetis")
    train_analysis_loader = create_analysis_loader(
        samples=data.train_samples,
        transform=data.ae_eval_transform,
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers,
    )
    train_latents, train_labels = encode_loader(autoencoder, train_analysis_loader, device)
    train_latent_stats = compute_latent_statistics(
        train_latents,
        train_labels,
        data.class_names,
    )
    save_latent_statistics_json(
        train_latent_stats,
        output_dir / "train_latent_statistics.json",
    )

    synthetic_samples = generate_synthetic_images(
        model=autoencoder,
        source_samples=data.train_samples,
        class_names=data.class_names,
        ae_transform=data.ae_eval_transform,
        output_dir=CONFIG.synthetic_output_dir,
        images_per_class=CONFIG.generated_images_per_class,
        noise_scale=CONFIG.synthetic_noise_scale,
        device=device,
        seed=CONFIG.seed,
        batch_size=CONFIG.batch_size,
    )
    print(f"Folder gambar sintetis : {CONFIG.synthetic_output_dir}")
    print(f"Total gambar sintetis  : {len(synthetic_samples)}")

    print_section("4. Analisis Latent Space dan Error")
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
    save_latent_metrics_bundle(latent_metrics, latent_metrics_path)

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
        class_stats=train_latent_stats,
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

    print_section("5. Training Classifier dengan Augmentasi Sintetis")
    classifier = build_model(
        model_name=CONFIG.model_name,
        num_classes=len(data.class_names),
        dropout=CONFIG.dropout,
        pretrained=CONFIG.pretrained,
        freeze_backbone=CONFIG.freeze_backbone,
        input_channels=CONFIG.image_channels,
    ).to(device)

    export_model_report(model=classifier, output_dir=classifier_assets_dir)
    classifier_graph_path = export_model_graph(
        model=classifier,
        input_size=(CONFIG.image_channels, CONFIG.image_size, CONFIG.image_size),
        output_dir=classifier_assets_dir,
        device=device,
        graph_name=f"{CONFIG.model_name}_architecture",
        depth=2,
    )
    print(f"Graph classifier     : {classifier_graph_path}")

    augmented_train_loader, synthetic_count = build_classifier_train_loader_with_synthetic(
        config=CONFIG,
        data=data,
        synthetic_root=CONFIG.synthetic_output_dir,
    )

    print(f"Sampel train asli    : {len(data.train_samples)}")
    print(f"Sampel sintetis      : {synthetic_count}")
    print(f"Total train classifier: {len(data.train_samples) + synthetic_count}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, classifier.parameters()),
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay,
    )

    classifier_checkpoint_path = output_dir / CONFIG.model_filename
    history, best_val_accuracy = train_model(
        model=classifier,
        train_loader=augmented_train_loader,
        val_loader=data.clf_val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=CONFIG.epochs,
        save_path=classifier_checkpoint_path,
        class_names=data.class_names,
        config=CONFIG,
    )

    history_path = output_dir / "training_history.json"
    curve_path = output_dir / "training_curve.png"
    save_json(history, history_path)
    plot_history(history, curve_path)

    classifier_checkpoint = load_checkpoint(classifier, classifier_checkpoint_path, device)
    print(f"Best validation accuracy: {classifier_checkpoint['best_val_accuracy']:.2f}%")

    print_section("6. Evaluasi Classifier")
    evaluation_output = evaluate_classifier(
        model=classifier,
        test_loader=data.clf_test_loader,
        class_names=data.class_names,
        output_dir=output_dir,
        device=device,
    )

    print_section("7. Ringkasan Output")
    print(f"Checkpoint AE             : {ae_checkpoint_path}")
    print(f"History AE                : {ae_history_path}")
    print(f"Curve AE                  : {ae_curve_path}")
    print(f"Latent metrics            : {latent_metrics_path}")
    print(f"Feature error metrics     : {feature_metrics_path}")
    print(f"Reconstruction gallery    : {reconstruction_plot_path}")
    print(f"Gambar sintetis           : {CONFIG.synthetic_output_dir}")
    print(f"Checkpoint classifier     : {classifier_checkpoint_path}")
    print(f"Best validation accuracy  : {best_val_accuracy:.2f}%")
    print(f"Classifier history        : {history_path}")
    print(f"Classifier curve          : {curve_path}")
    print(f"Test report               : {evaluation_output['report_path']}")
    print(f"Confusion matrix          : {evaluation_output['cm_path']}")


if __name__ == "__main__":
    main()
