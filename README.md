[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/4npL-M-q)
# Graded Challenge 5

*Graded Challenge ini dibuat guna mengevaluasi pembelajaran pada Hacktiv8 Data Science Fulltime Program khususnya pada konsep Classification*

_version: GAIAv2.2_

_update date: 20250816_

> *Sangat disarankan untuk mengerjakan tugas ini menggunakan Google Colab*

---

## Objectives

*Graded Challenge 5* ini dibuat dengan tujuan sebagai berikut:

- Mampu memperoleh data menggunakan Google BigQuery.

- Mampu mempersiapkan data untuk digunakan dalam modeling.

- Mampu memahami efek dari penambahan fitur terhadap performa dari model Machine Learning yang dibuat.

- Mampu mengimplementasikan Pipeline, Logistic Regression, dan Decision Tree untuk membuat sebuah prediksi.

- Mampu menganalisa model berbasis classification yang telah terbentuk.

---

## Dataset
### Source

1. Buka [Google Cloud Platform](https://console.cloud.google.com/), masuk ke BigQuery, lalu buka tab `data-to-insights` atau link [berikut](https://console.cloud.google.com/bigquery?p=data-to-insights&d=ecommerce&t=web_analytics&page=table) untuk langsung menuju ke dataset.

2. Gunakan dataset `ecommerce` dengan tabel `web_analytics`.

3. Detail informasi mengenai kolom pada tabel tersebut dapat Anda lihat [disini](https://support.google.com/analytics/answer/3437719?hl=en). 

4. Berikut adalah beberapa deskripsi tambahan untuk membantu Anda dalam memahami data yang diberikan terkait dengan Google Analytics dan Digital Marketing:

   | Column | Description |
   | --- | --- |
   | `will_buy_on_return_visit` | Menunjukkan apakah pengunjung akan melakukan pembelian saat mengunjungi kembali situs web <br> (`1` = Ya, `0` = Tidak) |
   | `totals.bounces` | Jumlah pengunjung yang langsung meninggalkan situs web tanpa melakukan aksi apapun |
   | `totals.timeOnSite` | Durasi waktu yang dihabiskan pengunjung di situs web |

   *Saran:  Fokuslah memahami kolom yang dijadikan sebagai fitur. Untuk informasi tentang kolom lainnya, Anda dapat melihat pada deskripsi dataset yang telah diberitahukan pada nomor 3.*

5. Lakukanlah pembuatan dataset seperti petunjuk pada bagian berikut ini.

### Dataset Creation

Pada kasus ini anda akan membuat 2 buah dataset untuk pelatihan model Machine Learning dengan ketentuan :

1. Dataset pertama : `dataset_1.csv`
   * Data ini adalah data yang akan dilatih menggunakan 2 fitur yaitu `totals.bounces` dan `totals.timeOnSite` dengan target `will_buy_on_return_visit`.
   * Simpanlah hasil query dibawah ini ke dalam file dengan nama `dataset_1.csv`.
   * Query yang anda gunakan untuk membuat dataset ini adalah sebagai berikut:
      ```sql
      SELECT * EXCEPT(fullVisitorId)
   
      FROM
        # Select the features
        (SELECT
          fullVisitorId,
          IFNULL(totals.bounces, 0) AS bounces,
          IFNULL(totals.timeOnSite, 0) AS time_on_site
        FROM
          `data-to-insights.ecommerce.web_analytics`
        WHERE
          totals.newVisits = 1 # New visitor only
          AND date BETWEEN '20160801' AND '20170531') # Only the first 10 months of data will be used

      JOIN
        (SELECT
          fullvisitorid,
          # Create the target
          IF(COUNTIF(totals.transactions > 0 AND totals.newVisits IS NULL) > 0, 1, 0) AS will_buy_on_return_visit
        FROM
            `data-to-insights.ecommerce.web_analytics`
        GROUP BY fullvisitorid)

      USING (fullVisitorId);
      ```
  
2. Dataset kedua : `dataset_2.csv`
   * Pada dataset kedua ini, Anda akan menambahkan beberapa fitur baru dari dataset pertama.
   * Dataset kedua ini akan berisi daftar column sebagai berikut :
     | Column |
     | --- |
     | `will_buy_on_return_visit` |
     | `latest_ecommerce_progress` |
     | `bounces` |
     | `time_on_site` |
     | `pageviews` |
     | `source` |
     | `medium` |
     | `channelGrouping` |
     | `deviceCategory` |
     | `country` |
   * Lengkapi query dibawah ini untuk membuat dataset baru dan simpan outputnya dengan nama `dataset_2.csv`.

     *Output Query ini akan menghasilkan 10 columns seperti yang dijelaskan pada poin sebelumnya. **Note: Anda diwajibkan untuk melengkapi query dibawah ini***
     ```sql
     WITH all_visitor_stats AS (
        SELECT
           fullvisitorid,
           ### 1. Create a label or target column named `will_buy_on_return_visit` and remove comments from the code.
           /*   Insert your code here   */
        FROM `data-to-insights.ecommerce.web_analytics`
        GROUP BY fullvisitorid)
   
     SELECT * EXCEPT(unique_session_id)
     FROM (
        SELECT
           CONCAT(fullvisitorid, CAST(visitId AS STRING)) AS unique_session_id,
           will_buy_on_return_visit,
           
           ### 2. Complete the following code by converting the data type to an integer and removing comments from the code.
           /*
           MAX(__(h.eCommerceAction.action_type AS ___)) AS latest_ecommerce_progress,
           */
   
           # User behavior on the website
           IFNULL(totals.bounces, 0) AS bounces,
           IFNULL(totals.timeOnSite, 0) AS time_on_site,
           totals.pageviews,
   
           # Source of the visitors
           trafficSource.source,
           trafficSource.medium,
           channelGrouping,
   
           # Device information
           device.deviceCategory,
   
           # User geography
           IFNULL(geoNetwork.country, "Unknown") AS country
   
       FROM `data-to-insights.ecommerce.web_analytics`,
           UNNEST(hits) AS h
   
       JOIN all_visitor_stats USING(fullvisitorid)
   
       WHERE
           totals.newVisits = 1 AND
           ### 3. Use data from the date with range '20160801' to '20170531'.
           /*   Insert your code here   */
   
       GROUP BY
           unique_session_id,
           will_buy_on_return_visit,
           bounces,
           time_on_site,
           totals.pageviews,
           trafficSource.source,
           trafficSource.medium,
           channelGrouping,
           device.deviceCategory,
           country)
     ```
   * Tampilkan juga 10 data pertama dan 10 data terakhir dari dataset ini.
---

## Problem

Tim Anda sedang melakukan analisis terhadap data dari Google Analytics yang berisi informasi tentang perilaku pengguna dari sebuah website e-commerce. Anda diminta untuk melakukan analisis dan membuat model Machine Learning untuk memprediksi apakah pengguna baru berkemungkinan akan melakukan pembelian dimasa mendatang atau tidak. Hasil prediksi tersebut nantinya dapat membantu tim marketing untuk memberikan promosi dan penawaran produk khususnya bagi user yang berpotensi melakukan pembelian.

### Lakukan pada bagian Exploratory Data Analysis (EDA)

**Gunakan file `dataset_2.csv`** yang Anda dapatkan dari bagian query yang Anda lakukan sebelumnya dan jawablah beberapa soal dibawah ini : 

1. Apakah fitur `bounces`, `time_on_site`, dan `pageviews` memiliki pengaruh yang cukup tinggi untuk memprediksi target `will_buy_on_return_visit`? *(Gunakan Python untuk menjawab pertanyaan ini)*

2. Apa jenis device yang paling sering digunakan oleh user di wilayah `Canada` yang berpotensi melakukan pembelian saat mengunjungi kembali website tersebut ? *(Gunakan Python untuk menjawab pertanyaan ini)*

### Lakukan pada Model Training dan Model Evaluation

#### A. MODELING 1

1. Buatlah model Machine Learning menggunakan `dataset_1.csv` dengan ketentuan :
   - Gunakan semua fitur pada dataset ini. Anda tidak perlu melakukan Feature Selection.
   - Untuk Feature Engineering yang lain, silakan Anda lakukan.
   - Algoritma yang akan Anda gunakan adalah Logistic Regression dan Decision Tree.
   - Pada saat training (melakukan `.fit()`), Anda diwajibkan menggunakan Pipeline.

2. Evaluasi performansi masing-masing model dengan cara :
   - Lakukan evaluasi dengan beberapa metrics Classificaiton. 
   - Lakukan juga evaluasi dengan menggunakan ROC-AUC. Buatlah sebuah Python Function untuk pengecekan `roc_auc_score` dengan kondisi seperti berikut :
      + **Good**: Jika `roc_auc_score` lebih besar dari `0.9`.
      + **Fair**: Jika `roc_auc_score` kurang dari sama dengan `0.9` dan lebih besar sama dengan dari `0.8`. 
      + **Decent**: Jika `roc_auc_score` kurang dari `0.8` dan lebih besar sama dengan dari `0.7`.
      + **Not Great**: Jika `roc_auc_score` kurang dari `0.7` dan lebih besar sama dengan dari `0.6`.
      + **Poor**: Jika `roc_auc_score` kurang dari `0.6`.
   - Jelaskan mengenai kelebihan dan kelemahan masing-masing model yang Anda buat.

#### B. MODELING 2

1. Setelah model Anda diimplementasikan dan dipakai oleh tim marketing, tim marketing memutuskan bahwa hasil dari model Machine Learning yang Anda buat kurang memuaskan sehingga Anda diminta untuk membuat model yang baru dengan tambahan fitur yang lain. Anda dapat menggunakan `dataset_2.csv` pada hal ini.

2. Lakukan pembuatan model Machine Learning menggunakan `dataset_2.csv` dengan ketentuan :
   - Anda diwajibkan melakukan Feature Selection dalam hal ini.
   - Feature Engineering yang lain tetap harus Anda lakukan.
   - Algoritma yang akan Anda gunakan adalah Logistic Regression dan Decision Tree.
   - Pada saat training (melakukan `.fit()`), Anda diwajibkan menggunakan Pipeline.

3. Evaluasi performansi masing-masing model yang terbentuk.
   - Jelaskan apakah masing-masing model tersebut overfit, good-fit atau underfit.
   - Apakah `roc_auc_score` merupakan metrics terbaik untuk evaluasi model tersebut atau adakah metrics lain yang cocok ?
   - **Berikan penjelasan apakah model tersebut memiliki performansi lebih bagus setelah penambahan fitur atau tidak.**
   - Jelaskan mengenai kelebihan dan kelemahan masing-masing model yang Anda buat.
   - Pilihlah 1 model yang memiliki performansi terbaik.

#### C. MODELING 3

1. Pada bagian **B. MODELING 2** sebelumnya, Anda telah menentukan model yang terbaik.

2. Lakukanlah Hyperparameter Tuning terhadap model yang terbaik ini.
   - Gunakan fitur yang telah Anda seleksi dan preprocessing sebelumnya pada bagian B. MODELING 2.
   - Lakukan Hyperparameter Tuning.
   - Bandingkan performansi model sebelum dan sesudah dilakukan Hyperparameter Tuning.
   - Diantara kedua model ini, simpan model yang memiliki performansi terbaik. Model ini akan digunakan dalam prediksi di bagian Model Inference.

### Lakukan pada Model Inference

Terdapat dua orang user yang memiliki kriteria dibawah ini. Berikan prediksi apakah masing-masing user akan melakukan pembelian dimasa mendatang atau tidak.

| User 1 | User 2 |
| --- | --- | 
| `latest_ecommerce_progress = 5` | `latest_ecommerce_progress = 4` |
| `bounces = 0` | `bounces = 0` |
| `time_on_site = 2489` | `time_on_site = 436` |
| `pageviews = 30` | `pageviews = 50` |
| `source = google` | `source = google` |
| `medium = organic` | `medium = referral` |
| `channelGrouping = Organic Search` | `channelGrouping = Organic Search` |
| `deviceCategory = desktop` | `deviceCategory = desktop` |
| `country = Canada` | `country = --null-value--` |

*Silakan cek kesesuaian data diatas dengan nama column pada datasetnya.*

---

## Instructions

_Graded Challenge 5_ dikerjakan dalam format _notebook_ dengan beberapa **kriteria wajib** di bawah ini:

1. Machine learning framework yang digunakan adalah _Scikit-Learn_.

2. Terdapat penggunaan library visualisasi, seperti _matplotlib_, _seaborn_, atau yang lain.

3. Isi _notebook_ harus mengikuti _outline_ di bawah ini:
   1. Perkenalan
      > Bab pengenalan harus diisi dengan identitas, gambaran besar dataset yang digunakan, dan objective yang ingin dicapai.

   2. Query SQL
      > Tulis query yang telah dibuat untuk membuat dataset dari Google Cloud Platform di bagian ini.

   3. Import Libraries
      > _Cell_ pertama pada _notebook_ **harus berisi dan hanya berisi** semua _library_ yang digunakan dalam _project_.

   4. Data Loading
      > Bagian ini berisi proses penyiapan data sebelum dilakukan eksplorasi data lebih lanjut. Proses Data Loading dapat berupa memberi nama baru untuk setiap kolom, mengecek ukuran dataset, dll.

   5. Exploratory Data Analysis (EDA)
      > Bagian ini berisi eksplorasi data pada dataset diatas dengan menggunakan query, grouping, visualisasi sederhana, dan lain sebagainya. **Jawab pertanyaan mengenai EDA yang telah ditentukan pada bagian ini. Anda juga dipersilakan melakukan eksplorasi lain mengenai EDA diluar dari pertanyaan yang diberikan diatas.**

   6. Modeling 1 - Dari dataset `dataset_1.csv`

      i. Feature Engineering
         > Bagian ini berisi proses mempersiapkan data untuk digunakan saat pelatihan model, seperti pembagian data menjadi train-test, transformasi data (normalisasi, encoding, dll.), dan proses-proses lain yang dibutuhkan.

      ii. Model Definition
         > Bagian ini berisi cell untuk mendefinisikan model. Jelaskan alasan menggunakan suatu algoritma/model, hyperparameter yang dipakai, jenis penggunaan metrics yang dipakai, dan hal lain yang terkait dengan model.

      iii. Model Training
         > Cell pada bagian ini hanya berisi code untuk melatih model dan output yang dihasilkan. Lakukan beberapa kali proses training dengan hyperparameter yang berbeda untuk melihat hasil yang didapatkan. Analisis dan narasikan hasil ini pada bagian Model Evaluation.

      iv. Model Evaluation
         > Pada bagian ini, dilakukan evaluasi model yang harus menunjukkan bagaimana performa model berdasarkan metrics yang dipilih. Hal ini harus dibuktikan dengan visualisasi tren performa dan/atau tingkat kesalahan model. **Lakukan analisis terkait dengan hasil pada model dan tuliskan hasil analisisnya**.
   
   7. Modeling 2 - Dari dataset `dataset_2.csv`

      i. Feature Engineering
         > Bagian ini berisi proses mempersiapkan data untuk digunakan saat pelatihan model, seperti pembagian data menjadi train-test, transformasi data (normalisasi, encoding, dll.), dan proses-proses lain yang dibutuhkan.

      ii. Model Definition
         > Bagian ini berisi cell untuk mendefinisikan model. Jelaskan alasan menggunakan suatu algoritma/model, hyperparameter yang dipakai, jenis penggunaan metrics yang dipakai, dan hal lain yang terkait dengan model.

      iii. Model Training
         > Cell pada bagian ini hanya berisi code untuk melatih model dan output yang dihasilkan. Lakukan beberapa kali proses training dengan hyperparameter yang berbeda untuk melihat hasil yang didapatkan. Analisis dan narasikan hasil ini pada bagian Model Evaluation.

      iv. Model Evaluation
         > Pada bagian ini, dilakukan evaluasi model yang harus menunjukkan bagaimana performa model berdasarkan metrics yang dipilih. Hal ini harus dibuktikan dengan visualisasi tren performa dan/atau tingkat kesalahan model. **Lakukan analisis terkait dengan hasil pada model dan tuliskan hasil analisisnya**.
   
   8. Modeling 3 - Hyperparameter Tuning 
      
      i. Hyperparameter Tuning - Training
         > Pada bagian ini, lakukan Hyperparameter Tuning terhadap sebuah model. Anda hanya melakukan Hyperparameter Tuning terhadap model terbaik saja yang anda dapatkan pada bagian `Modeling 2`.

      ii. Hyperparameter Tuning - Evaluation
         > Pada bagian ini, lakukan evaluasi sebelum dan sesudah dilakukan Hyperparameter Tuning. Jelaskan mengenai performansi dari kedua model ini berdasarkan metrics yang dipilih. Hal ini harus dibuktikan dengan visualisasi tren performa dan/atau tingkat kesalahan model. **Lakukan analisis terkait dengan hasil pada model dan tuliskan hasil analisisnya**.

   9. Model Saving
      > Pada bagian ini, dilakukan proses penyimpanan model dan file-file lain yang terkait dengan hasil proses pembuatan model. Pilihlah 1 model yang terbaik berdasarkan hasil evaluasi sebelumnya. **Nyatakan secara jelas model mana yang Anda anggap sebagai model terbaik. Model terbaik ini akan digunakan kembali dalam melakukan Model Inference.**
   
   10. Model Inference
       > Model yang sudah dilatih akan dicoba pada data yang bukan termasuk ke dalam train-set ataupun test-set. Data ini harus dalam format yang asli, bukan data yang sudah di-scaled. **Model Inference harus berada pada notebook yang berbeda dari notebook yang dipakai untuk pembuatan model.**
   
   11. Pengambilan Kesimpulan
       > Pada bagian terakhir ini, **harus berisi** kesimpulan yang mencerminkan hasil yang didapat dengan _objective_ yang sudah ditulis di bagian pengenalan.

---

## Submission

* Simpan assignment pada sesi ini dengan nama :
  - Modeling : `P1G5_<nama-student>.ipynb`, misal `P1G5_raka_ardhi.ipynb`.
  - Model Inference : `P1G5_<nama-student>_inf.ipynb`, misal `P1G5_raka_ardhi_inf.ipynb`.

* Push assignment yang telah Anda buat ke akun GitHub Classroom Anda masing-masing.

* Sebelum Anda submit, pastikan untuk melakukan running ulang code yang telah Anda buat. Hal ini bertujuan untuk memastikan tidak ada bagian code yang mengalami error.

---

## Rubrics

### Code Review

| Criteria | Sub Criteria | Meet Expectations | Points |
| --- | --- | --- | --- |
| SQL | - | Mampu melakukan query data dengan kriteria yang telah diberikan | 10 |
| Modeling-1 | Feature Engineering | Mampu melakukan preprocessing dataset sebelum melakukan proses modeling (split data, normalisasi, encoding, dll) | 15 |
| Modeling-1 | Logistic Regression - Algorithm | Mampu mengimplementasikan syntax Logistic Regression dengan menggunakan Scikit-Learn | 2.5 |
| Modeling-1 | Logistic Regression - Pipeline | Mampu menggabungkan Feature Engineering dan algoritma Logistic Regression menjadi satu kesatuan | 5 |
| Modeling-1 | Decision Tree - Algorithm | Mampu mengimplementasikan syntax Decision Tree  dengan menggunakan Scikit-Learn | 2.5 |
| Modeling-1 | Decision Tree - Pipeline | Mampu menggabungkan Feature Engineering dan algoritma Decision Tree menjadi satu kesatuan | 5 |
| Modeling-2 | Feature Engineering | Mampu melakukan preprocessing dataset sebelum melakukan proses modeling (split data, normalisasi, encoding, dll) | 35 |
| Modeling-2 | Logistic Regression - Algorithm | Mampu mengimplementasikan syntax Logistic Regression dengan menggunakan Scikit-Learn | 2.5 |
| Modeling-2 | Logistic Regression - Pipeline | Mampu menggabungkan Feature Engineering dan algoritma Logistic Regression menjadi satu kesatuan | 5 |
| Modeling-2 | Decision Tree - Algorithm | Mampu mengimplementasikan syntax Decision Tree  dengan menggunakan Scikit-Learn | 2.5 |
| Modeling-2 | Decision Tree - Pipeline | Mampu menggabungkan Feature Engineering dan algoritma Decision Tree menjadi satu kesatuan | 5 |
| Modeling-3 | Hyperparameter Tuning - Training | Mampu mengimplementasikan Hyperparameter Tuning dengan Scikit-Learn | 10 |
| Model Inference | - | Mencoba model yang telah dibuat dengan data baru | 10 |
| Runs Perfectly | - | Kode berjalan tanpa ada error. Seluruh kode berfungsi dan dibuat dengan benar | 10 |

### Readability

| Criteria | Sub Criteria | Meet Expectations | Points |
| --- | --- | --- | --- |
| Tertata Dengan Baik | - | Semua baris kode terdokumentasi dengan baik dengan Markdown untuk penjelasan kode | 15 |

```
Kriteria tertata dengan baik diantaranya adalah: 

1. Terdapat section Perkenalan yang jelas dan lengkap terkait masalah dan latar belakang masalah yang akan diselesaikan.
2. Tidak menyalin markdown dari tugas lain.
3. Import library rapih (terdapat dalam 1 cell dan tidak ada unused libs).
4. Pemakaian fungsi markdown yang optimal (Heading, text formating, dll).
5. Terdapat komentar pada setiap baris kode.
6. Adanya pemisah yang jelas antar section, dll.
7. Tidak adanya typo.
```

### Analysis

| Criteria | Sub Criteria | Meet Expectations | Points |
| --- | --- | --- | --- |
| Modeling-1 | Model Analysis | Menganalisa informasi dari model yang telah dibuat | 30 |
| Modeling-2 | Model Analysis | Menganalisa informasi dari model yang telah dibuat | 30 |
| Modeling-3 | Model Analysis | Menganalisa informasi dari model yang telah dibuat | 15 |
| Overall Analysis | - | Menarik informasi/kesimpulan dari keseluruhan kegiatan yang dilakukan | 15 |

```
Contoh kriteria analisa yang baik diantaranya adalah: 

1. Terdapat penjelasan macam-macam hasil metric evaluasi dan interpretasinya terhadap kasus yang diselesaikan.
2. Dapat menjelaskan KELEBIHAN dan KELEMAHAN dari model yang dibuat DENGAN KAITANNYA DENGAN DOMAIN BUSINESS YANG DIHADAPI yang dibuktikan dengan eksplorasi sederhana (grafik, plot, teori, dll).
3. Dapat memberikan statement untuk improvement selanjutnya dari model yang dibuat. 
4. Dapat menyebutkan insight yang dapat diambil setelah proses EDA, dll.
```
---

```
Total Points : 225
```

---

## Notes

* Deadline : 
  - Default : Phase 1 Week 2 Day 5 pukul 18:00 WIB.
  - Deadline dapat berubah jika terdapat kondisi khusus seperti hari libur atau hal lain.
  - Silakan cek kembali mengenai deadline tugas ini pada repository Anda atau silakan tanyakan ke instruktur/buddy Anda.

* **Keterlambatan pengumpulan tugas mengakibatkan skor Graded Challenge 5 menjadi 0.**
