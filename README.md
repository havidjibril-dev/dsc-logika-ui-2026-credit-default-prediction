# DSC LOGIKA UI 2026: Prediksi Gagal Bayar Kredit Konsumen

**Solusi Babak Penyisihan Data Science Competition LOGIKA UI 2026 | Tim AKUN FOKUS SKRIPSI | Top 25% Private Leaderboard**

[![DSC LOGIKA UI 2026](https://img.shields.io/badge/DSC%20LOGIKA%20UI-2026-0b5394)](https://www.kaggle.com/competitions/data-science-competition-logika-ui-2026/overview)
[![Babak Penyisihan](https://img.shields.io/badge/Babak-Penyisihan-6a1b9a)](#hasil-babak-penyisihan)
[![Top 25% Private Leaderboard](https://img.shields.io/badge/Private%20Leaderboard-Top%2025%25-2e7d32)](#hasil-babak-penyisihan)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20beff?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/data-science-competition-logika-ui-2026/overview)
[![Python](https://img.shields.io/badge/Python-3-3776ab?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> [!IMPORTANT]
> Repo ini adalah solusi **babak penyisihan DSC LOGIKA UI 2026**. Pada babak ini tim **AKUN FOKUS SKRIPSI (No. Tim DSC0165)** menempati posisi **Top 25% pada Private Leaderboard** Kaggle.

Repo ini memuat notebook, bobot seluruh model, dan dokumentasi solusi kami untuk Data Science Competition (DSC) LOGIKA UI 2026, lomba data science yang diselenggarakan LOGIKA Universitas Indonesia di Kaggle. Tugasnya adalah memprediksi probabilitas seorang peminjam mengalami gagal bayar serius pada pinjaman konsumen di Indonesia, dinilai dengan metrik Kolmogorov-Smirnov (KS). Semua hasil di sini bisa direproduksi: notebook inferensi menghasilkan berkas submisi yang identik sampai hash MD5 dengan submisi final kami.

*English summary is available [below](#english-summary).*

## Daftar isi

- [Hasil babak penyisihan](#hasil-babak-penyisihan)
- [Tim](#tim)
- [Tentang lomba](#tentang-lomba)
- [Ringkasan solusi](#ringkasan-solusi)
- [Temuan dari data](#temuan-dari-data)
- [Isi repo](#isi-repo)
- [Cara menjalankan](#cara-menjalankan)
- [Bobot model](#bobot-model)
- [English summary](#english-summary)
- [Lisensi dan sitasi](#lisensi-dan-sitasi)

## Hasil babak penyisihan

| | |
|---|---|
| Lomba | Data Science Competition LOGIKA UI 2026 (DSC LOGIKA UI 2026) |
| Penyelenggara | LOGIKA UI 2026, Universitas Indonesia |
| Babak | Penyisihan, daring di Kaggle Competition |
| Periode | 11 sampai 30 Oktober 2026 |
| Tim | AKUN FOKUS SKRIPSI (No. Tim DSC0165) |
| **Hasil** | **Top 25% Private Leaderboard** |

Leaderboard babak penyisihan terbagi dua: public dihitung dari sekitar 30% data test dan private dari 70% sisanya. Peringkat akhir memakai private leaderboard, dan di sana tim kami berada di Top 25%.

## Tim

| Nama | Peran |
|---|---|
| Havid Jibril Pamenan | Ketua tim ([GitHub](https://github.com/havidjibril-dev), [LinkedIn](https://www.linkedin.com/in/havidjibril), [Kaggle](https://www.kaggle.com/havidjibril), [ORCID](https://orcid.org/0009-0004-3033-8368)) |
| Lu'lu'atul Khalifiyah | Anggota tim |

Setiap anggota membangun pipeline sendiri selama penyisihan. Submisi final memakai pipeline fitur berjendela waktu yang dikembangkan Lu'lu'atul, digabung dengan fitur aktuaria dari pipeline Jibril, lalu dirapikan untuk submisi final: penguncian determinisme, penyimpanan bobot semua model, dan pemisahan notebook pelatihan dan inferensi.

## Tentang lomba

**Masalah.** Untuk setiap aplikasi pinjaman, prediksi probabilitas peminjam mencapai keterlambatan 90 hari atau lebih (end-of-day DPD ≥ 90) dalam 12 bulan kalender setelah pencairan. Target bernilai 1 jika itu terjadi dan 0 jika tidak. Proporsi gagal bayar di data latih sekitar 13,6%.

**Data.** Delapan tabel yang terhubung lewat ID: `train_applications`, `test_applications` (70.000 dan 30.000 aplikasi), `customer_profiles`, `previous_applications`, `repayment_history`, `account_behavior`, `bureau_observations`, dan `ecommerce_transactions` (sekitar 4,36 juta item belanja). Setiap aplikasi punya `decision_datetime` sebagai batas informasi, sehingga fitur dibangun dari catatan sebelum waktu itu.

**Metrik.** Statistik Kolmogorov-Smirnov antara sebaran skor kelas 1 dan kelas 0. Karena KS ditentukan oleh urutan skor, submisi kami berisi peringkat skor yang dinormalkan ke selang 0 sampai 1.

**Aturan penting babak penyisihan.** Wajib Python, memakai data panitia saja, seluruh feature engineering ditulis manual (AutoML dan automated feature engineering dilarang), maksimal 3 submisi per hari, dan notebook harus dapat dijalankan ulang dengan output yang sama dengan submisi yang dipilih. Solusi kami memenuhi semua ketentuan tersebut.

## Ringkasan solusi

```mermaid
flowchart TD
    A["8 tabel CSV<br/>aplikasi, profil, aplikasi lama, cicilan,<br/>rekening, bureau, e-commerce"] --> B["Batas informasi per aplikasi<br/>(decision_datetime)"]
    B --> C["Agregasi berjendela waktu<br/>90, 180, 365 hari, seluruh riwayat<br/>880 fitur"]
    C --> D["Fitur aktuaria: tingkat pinjaman,<br/>rantai Markov DPD, hazard DPD 30,<br/>kredibilitas Bühlmann harga satuan"]
    D --> E["+ 9 fitur e-commerce<br/>+ 24 fitur residual<br/>+ 27 fitur kapasitas bayar<br/>= 940 fitur"]
    E --> F["Seleksi 300 fitur di dalam lipatan<br/>(gain LightGBM, StratifiedKFold 5)"]
    F --> G["6 keluarga model<br/>LightGBM extra-trees, LightGBM residual,<br/>XGBoost, CatBoost, regresi logistik, PLTR"]
    G --> H["Gabungan peringkat berbobot<br/>(bobot dipilih bersarang)"]
    H --> I["Submission CSV + cek MD5"]
```

### 1. Fitur

**Agregasi berjendela waktu (880 fitur).** Untuk setiap tabel kami menulis daftar sinyal secara manual, lalu meringkasnya per nasabah pada jendela 90, 180, 365 hari, dan seluruh riwayat sebelum keputusan dengan statistik yang dipilih per tabel (rata-rata, maksimum, minimum, jumlah, nilai terakhir, simpangan baku) ditambah tren bulanan. Contohnya laju telat dan DPD maksimum cicilan, keterlambatan berbobot waktu dengan paruh waktu 30, 90, dan 270 hari, arus masuk dan keluar rekening, kredit mirip gaji, hari saldo rendah, skor dan utilisasi bureau per penyedia, serta belanja, pembatalan, dan pembayaran COD di e-commerce.

**Fitur aktuaria dan risiko kredit.** Setiap pinjaman lama diringkas dulu (keterlambatan, DPD maksimum, kekurangan bayar, sisa kewajiban, status aktif atau lunas) lalu diagregasi per nasabah. Status DPD cicilan dimodelkan sebagai rantai Markov (lancar, 1 sampai 29, 30 sampai 59, 60 sampai 89, 90+) untuk peluang pulih dan menggelinding, dengan rasio keterlambatan aktual terhadap harapan (A/E) menurut urutan cicilan, bunga, dan tenor, serta hazard waktu menuju DPD 30 dengan prior empiris-Bayes. Di e-commerce, harga satuan barang dibandingkan dengan median kategorinya dan rata-rata per nasabah disusutkan dengan kredibilitas Bühlmann, dan laju belanja 7 sampai 60 hari terakhir dibandingkan dengan kebiasaan nasabah itu sendiri.

**Fitur residual (24).** Informasi khas fitur riwayat cicilan setelah bagian yang sudah tercermin di tabel lain dipisahkan. LightGBM regresi memprediksi fitur sasaran dari fitur keluarga lain (KFold 5, murni dari fitur input sehingga bebas kebocoran label), lalu fitur residualnya adalah nilai asli dikurangi prediksi. Ada 120 model regresi tersimpan (24 sasaran x 5 lipatan).

**Fitur kapasitas bayar (27).** Membandingkan kewajiban dengan pemasukan nyata di rekening, misalnya cicilan baru ditambah cicilan aktif terhadap kredit mirip gaji, dan sisa kewajiban terhadap pemasukan setahun.

### 2. Model

Validasi memakai StratifiedKFold 5 lipatan (seed 42). Di setiap lipatan, 300 fitur teratas dipilih dengan gain LightGBM yang dilatih hanya pada data latih lipatan itu, dan semua transformasi (kuantil ke normal, median, dummy) dipasang di dalam lipatan, sehingga skor out-of-fold bersih dari pengaruh seleksi fitur. Anggota ensemble:

| Anggota | Model | Bobot akhir |
|---|---|---|
| `gbdt` | Rata-rata peringkat dua LightGBM extra-trees (`et_d2`: kedalaman 2, `et_l7`: 7 daun) | 0,248 |
| `resid` | LightGBM yang mulai dari separuh logit regresi logistik | 0,346 |
| `xgb` | XGBoost dengan early stopping | 0,108 |
| `cat` | CatBoost dengan early stopping | 0,125 |
| `lr` | Regresi logistik pada fitur yang ditransformasi kuantil | 0,121 |
| `pltr` | Penalised Logistic Tree Regression (Dumitrescu dkk., 2022) | 0,051 |

Prediksi test setiap anggota adalah 0,5 x peringkat rata-rata lima model lipatan ditambah 0,5 x peringkat model yang dilatih ulang di seluruh data latih. Bobot gabungan dipilih secara bersarang dari 407 kandidat (bobot awal, 400 bobot acak Dirichlet, dan enam bobot tunggal), lalu disusutkan 50% ke bobot awal agar bobotnya stabil dan tergeneralisasi dengan baik.

### 3. Reproduksibilitas

Pelatihan penuh berjalan sekitar 46 menit di Kaggle GPU T4 x2. Kami memisahkannya menjadi dua notebook: notebook pelatihan yang menyimpan bobot semua model, dan notebook inferensi yang membangun fitur, memuat bobot, dan menulis submisi dalam sekitar 3 menit. Notebook pelatihan mengunci jumlah thread BLAS dan LightGBM, setiap model memakai seed tetap dengan urutan baris yang stabil, dan sel terakhir mencetak hash MD5 submisi lalu membandingkannya dengan submisi final Kaggle (`00f2f27445ece24722a8eefe732903a6`).

## Temuan dari data

Beberapa karakteristik data yang membentuk desain pipeline di atas:

1. **Train dan test berasal dari sebaran yang sama.** Validasi adversarial memberi AUC sekitar 0,50 dan komposisi segmen nasabah identik, jadi validasi silang berstrata adalah pembanding yang tepat untuk data test.
2. **Sekitar 30% nasabah adalah nasabah baru** yang pertama kali mengajukan pinjaman. Informasi mereka bersumber dari profil, bureau aplikasi kini, dan e-commerce, sehingga ringkasan e-commerce dan bureau yang kaya menjadi kunci untuk segmen ini.
3. **Sinyal datang dari tiga saluran yang hampir saling bebas**: harga satuan dan laju belanja menjelang pengajuan, keterlambatan cicilan pinjaman lama, dan skor bureau beserta tier bunga. Sinyalnya hampir aditif, sehingga regresi logistik pada fitur yang ditransformasi tetap bersaing dengan pohon dangkal, dan gabungan keduanya lebih baik dari masing-masing.
4. **Harga satuan relatif kategori** adalah salah satu sinyal terkuat. Calon gagal bayar cenderung membeli barang yang lebih mahal dari median kategorinya, dan selisih itu makin lebar menjelang pengajuan.
5. **Efek kalender pada label.** Untuk keputusan bulan Mei, jendela setelah cicilan ke-9 (jatuh tempo Februari) adalah 89 hari, sehingga cicilan yang bisa memicu DPD 90 berjumlah 8. Laju gagal bayar aplikasi Mei sekitar 8/9 dari bulan lain. Efeknya berupa pergeseran level pada satu bulan dengan pengaruh yang sangat kecil pada peringkat, sehingga pipeline memakai label apa adanya.
6. **DPD tercatat mengikuti panjang bulan.** Telat satu bulan tercatat sebagai 27 sampai 30 hari, tergantung jumlah hari di bulan jatuh tempo, sehingga ambang tetap 30, 60, dan 90 hari membagi kejadian yang sama menurut panjang bulan. Label DPD 90 pun ikut bergantung kalender, karena tiga bulan telat yang melewati Februari tercatat 88 atau 89 hari.

## Isi repo

```
dsc-logika-ui-2026-credit-default-prediction/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                                      cara menaruh data kompetisi
└── notebooks/
    ├── DSC0165_AKUNFOKUSSKRIPSI_Pelatihan.ipynb       pelatihan, menghasilkan bobot dan submisi
    └── DSC0165_AKUNFOKUSSKRIPSI_Notebook.ipynb        inferensi, notebook yang dikumpulkan ke panitia
```

Bobot model tersedia sebagai aset di [GitHub Release v1.0](https://github.com/havidjibril-dev/dsc-logika-ui-2026-credit-default-prediction/releases/tag/v1.0) supaya repo tetap ringan.

Data kompetisi adalah milik panitia dan bisa diunduh dari [halaman kompetisi Kaggle](https://www.kaggle.com/competitions/data-science-competition-logika-ui-2026/data) setelah bergabung dengan kompetisi.

## Cara menjalankan

### Di Kaggle (paling mudah)

1. Buka notebook `notebooks/DSC0165_AKUNFOKUSSKRIPSI_Notebook.ipynb` di Kaggle (File, Import Notebook).
2. Tambahkan data kompetisi lewat Add Input (Data Science Competition LOGIKA UI 2026).
3. Pilih accelerator GPU T4 x2 dan aktifkan Internet (Settings, Internet On). Notebook mengunduh bobot otomatis dari GitHub Release, dengan Google Drive sebagai cadangan.
4. Jalankan Run All. Sel terakhir menulis `DSC0165_AKUNFOKUSSKRIPSI_Submission.csv` dan mencetak apakah MD5-nya identik dengan submisi final.

Untuk melatih ulang dari nol, jalankan `notebooks/DSC0165_AKUNFOKUSSKRIPSI_Pelatihan.ipynb` dengan accelerator GPU T4 x2 dan data kompetisi sebagai Input. Notebook ini berjalan offline sekitar satu jam, menyimpan semua bobot ke `DSC0165_AKUNFOKUSSKRIPSI_Bobot.zip`, mencetak MD5 submisi, dan memverifikasi bahwa bobot yang dimuat ulang menghasilkan prediksi yang sama persis.

### Di komputer sendiri

```bash
git clone https://github.com/havidjibril-dev/dsc-logika-ui-2026-credit-default-prediction.git
cd dsc-logika-ui-2026-credit-default-prediction
pip install -r requirements.txt
```

Letakkan delapan CSV kompetisi di folder `data/` dan, untuk penggunaan offline, letakkan `DSC0165_AKUNFOKUSSKRIPSI_Bobot.zip` dari Release di folder repo. Notebook mencari data dan bobot di folder kerja secara otomatis, lalu jalankan notebook dari folder `notebooks/` atau dari akar repo.

Hash MD5 yang sama persis dengan submisi final paling terjamin di lingkungan Kaggle dengan versi pustaka pada `requirements.txt` dan CPU 4 inti atau lebih. Di mesin lain prediksinya setara, dengan korelasi peringkat sekitar 0,99999.

## Bobot model

Aset `DSC0165_AKUNFOKUSSKRIPSI_Bobot.zip` (39,5 MB, 194 berkas) di Release v1.0 berisi:

| Folder atau berkas | Isi |
|---|---|
| `lipatan1/` sampai `lipatan5/` | Model setiap lipatan: `et_d2_seed11.txt`, `et_l7_seed11.txt`, `resid_seed11.txt` (LightGBM), `xgb.ubj`, `cat.cbm`, `lr.joblib`, `pltr.joblib`, transformasi kuantil, dan daftar 300 fitur terpilih |
| `penuh/` | Model yang sama, dilatih ulang di seluruh data latih |
| `kejutan/` | 120 model LightGBM regresi untuk 24 fitur residual dan daftar kolom inputnya |
| `gabungan.json` | Bobot awal, bobot per lipatan, bobot akhir, dan 407 kandidat bobot gabungan |

MD5 arsip: `bb6967065b334db1970ca6e76a172327`.

## English summary

This repository contains the **preliminary round** solution of team **AKUN FOKUS SKRIPSI** (team ID DSC0165) for the **Data Science Competition LOGIKA UI 2026 (DSC LOGIKA UI 2026)**, a Kaggle competition organised by LOGIKA Universitas Indonesia. **Our team finished in the Top 25% of the private leaderboard.**

The task is to predict the probability that an Indonesian consumer loan reaches 90+ days past due within 12 calendar months of origination, evaluated with the Kolmogorov-Smirnov (KS) statistic. The data is multi-table (applications, customer profiles, previous applications, repayment history, monthly account behaviour, credit bureau reports and e-commerce transactions) with a strict information cutoff at each application's decision time.

Our pipeline builds 940 hand-crafted features: time-windowed aggregates of every table, actuarial credit-risk features (loan-level summaries, Markov transitions between DPD states, empirical-Bayes hazard to DPD 30, Bühlmann-credibility unit-price premium in e-commerce), 24 residual features and 27 repayment-capacity features. Six model families (two LightGBM extra-trees models, a LightGBM booster starting from a logistic-regression offset, XGBoost, CatBoost, logistic regression and PLTR) are trained with 5-fold stratified CV, using in-fold feature selection of 300 features, and blended on ranks with nested weight selection. Training and inference are split into two notebooks, all weights are published in the v1.0 release, and the inference notebook reproduces the final Kaggle submission byte for byte (MD5 check).

## Lisensi dan sitasi

Kode dan bobot model dirilis dengan [Lisensi MIT](LICENSE). Data kompetisi adalah milik panitia LOGIKA UI 2026.

Kalau repo ini membantu pekerjaanmu, kamu bisa mengutipnya lewat tombol "Cite this repository" di GitHub (berkas [CITATION.cff](CITATION.cff)).

---

**Kata kunci:** DSC LOGIKA UI 2026, Data Science Competition LOGIKA UI 2026, LOGIKA UI 2026, LOGIKA Universitas Indonesia, babak penyisihan, Kaggle, prediksi gagal bayar, credit scoring, credit risk, probability of default, Kolmogorov-Smirnov, LightGBM, XGBoost, CatBoost, PLTR, feature engineering, tabular multi-tabel.
