# Framework Autoencoder + CNN Classifier

Project ini sekarang memakai workflow dua tahap:

1. `Conditional Autoencoder` dilatih untuk mempelajari representasi latent tiap kelas.
2. Autoencoder menghasilkan gambar sintetis per kelas ke folder `outputs/generate_sinthetis_image/<class_name>`.
3. Gambar sintetis digabung ke train set untuk melatih classifier CNN custom atau pretrained.
4. Evaluasi akhir menampilkan confusion matrix, kurva loss/accuracy classifier, distribusi latent space, dan error fitur real-vs-sintetis.


![banana ripeness Autoencoder](./banana%20ripeness%20autoencoder.png)


## Struktur dataset

```text
dataset/
├── banana_ripeness/
│   ├── unripe/
│   ├── ripe/
│   └── overripe/
├── cxr/
│   ├── normal/
│   └── pneumonia/
└── retinal_oct/
    ├── class_1/
    └── class_2/
```

Aturan:

```text
1 sub-folder = 1 kelas
nama sub-folder = nama kelas
```

## Menjalankan training lengkap

```bash
python train.py
```

Tahap yang dijalankan:

1. Split dataset train/val/test
2. Train conditional autoencoder
3. Generate gambar sintetis per kelas
4. Analisis latent space dan feature distance
5. Train classifier dengan train set asli + sintetis
6. Evaluasi test set classifier

## Menjalankan evaluasi ulang

```bash
python evaluate.py
```

## Output utama

```text
outputs/
├── best_autoencoder.pth
├── best_model.pth
├── autoencoder_training_history.json
├── autoencoder_training_curve.png
├── training_history.json
├── training_curve.png
├── confusion_matrix_test.png
├── test_report.txt
├── latent_space_distribution.png
├── latent_space_metrics.json
├── feature_error_distribution.png
├── feature_error_metrics.json
├── reconstruction_gallery.png
└── generate_sinthetis_image/
    ├── class_name_1/
    └── class_name_2/
```

## Konfigurasi penting di `.env`

- `MODEL_NAME`: classifier downstream (`simple_cnn`, `resnet18`, `mobilenet_v3_small`, `efficientnet_b0`)
- `AE_LATENT_DIM`: ukuran latent space autoencoder
- `GENERATED_IMAGES_PER_CLASS`: jumlah gambar sintetis yang dibuat untuk tiap kelas
- `SYNTHETIC_NOISE_SCALE`: besar variasi latent saat generate
- `IMAGE_SIZE`: harus habis dibagi `32`

## Catatan

- Gambar sintetis dibuat berdasarkan distribusi latent per kelas dari data train.
- Grafik error fitur membandingkan:
  - gambar asli vs rekonstruksinya sendiri
  - gambar sintetis vs gambar real terdekat pada kelas yang sama di latent space


