# deteksi-penyakit-daun-padi

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Pertanian%20%26%20Pangan-84CC16?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Klasifikasi penyakit daun padi (blast, blight, healthy) dengan CNN PyTorch dan penjelasan Grad-CAM yang diimplementasikan dari nol.

![Preview deteksi-penyakit-daun-padi](assets/preview.png)

## Struktur Proyek

```
deteksi-penyakit-daun-padi/
├── .gitignore
├── requirements.txt
├── dataset/
│   ├── blast/
│   │   ├── blast_00.jpg
│   │   ├── blast_01.jpg
│   │   ├── blast_02.jpg
│   │   ├── blast_03.jpg
│   │   ├── blast_04.jpg
│   │   ├── blast_05.jpg
│   │   ├── blast_06.jpg
│   │   ├── blast_07.jpg
│   │   ├── blast_08.jpg
│   │   ├── blast_09.jpg
│   │   ├── blast_10.jpg
│   │   ├── blast_11.jpg
│   │   ├── blast_12.jpg
│   │   ├── blast_13.jpg
│   │   ├── blast_14.jpg
│   │   ├── blast_15.jpg
│   │   ├── blast_16.jpg
│   │   ├── blast_17.jpg
│   │   ├── blast_18.jpg
│   │   ├── blast_19.jpg
│   │   ├── blast_20.jpg
│   │   ├── blast_21.jpg
│   │   ├── blast_22.jpg
│   │   ├── blast_23.jpg
│   │   ├── blast_24.jpg
│   │   ├── blast_25.jpg
│   │   ├── blast_26.jpg
│   │   ├── blast_27.jpg
│   │   ├── blast_28.jpg
│   │   ├── blast_29.jpg
│   ├── blight/
│   │   ├── blight_00.jpg
│   │   ├── blight_01.jpg
│   │   ├── blight_02.jpg
│   │   ├── blight_03.jpg
│   │   ├── blight_04.jpg
│   │   ├── blight_05.jpg
│   │   ├── blight_06.jpg
│   │   ├── blight_07.jpg
│   │   ├── blight_08.jpg
│   │   ├── blight_09.jpg
│   │   ├── blight_10.jpg
│   │   ├── blight_11.jpg
│   │   ├── blight_12.jpg
│   │   ├── blight_13.jpg
│   │   ├── blight_14.jpg
│   │   ├── blight_15.jpg
│   │   ├── blight_16.jpg
│   │   ├── blight_17.jpg
│   │   ├── blight_18.jpg
│   │   ├── blight_19.jpg
│   │   ├── blight_20.jpg
│   │   ├── blight_21.jpg
│   │   ├── blight_22.jpg
│   │   ├── blight_23.jpg
│   │   ├── blight_24.jpg
│   │   ├── blight_25.jpg
│   │   ├── blight_26.jpg
│   │   ├── blight_27.jpg
│   │   ├── blight_28.jpg
│   │   ├── blight_29.jpg
│   ├── healthy/
│   │   ├── healthy_00.jpg
│   │   ├── healthy_01.jpg
│   │   ├── healthy_02.jpg
│   │   ├── healthy_03.jpg
│   │   ├── healthy_04.jpg
│   │   ├── healthy_05.jpg
│   │   ├── healthy_06.jpg
│   │   ├── healthy_07.jpg
│   │   ├── healthy_08.jpg
│   │   ├── healthy_09.jpg
│   │   ├── healthy_10.jpg
│   │   ├── healthy_11.jpg
│   │   ├── healthy_12.jpg
│   │   ├── healthy_13.jpg
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/train_cnn.py
python src/predict.py
```

Model tersimpan di `models/daun_padi.pt`; hasil Grad-CAM di `gradcam_blast.png`.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
