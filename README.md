# UAS Machine Learning — K-Means, PCA, & Q-Learning

**Nama:** Wahyu Saputra
**NIM:** 241011402105
**Kelas:** Reg B
**`RANDOM_STATE`:** 5 (2 digit terakhir NIM)

## Isi Repositori

| File | Keterangan |
|---|---|
| `tugas_UAS.ipynb` | Notebook jawaban lengkap (sudah dijalankan / *Run All*, semua output dan grafik tampil) |
| `README.md` | Ringkasan identitas dan hasil |
| `Kopi_Data.csv` | Dataset pelanggan kedai kopi (120 data, 2 fitur) |
| `Smartphone_Data.csv` | Dataset spesifikasi smartphone (120 data, 7 fitur) |
| `Maze_Map.csv` | Peta labirin 7×9 untuk Q-Learning |

Seluruh model (`StandardScaler`, `KMeans`, `PCA`, `silhouette_score`) dan environment (`GridWorld`, `QLearning`, `draw_grid`) diimplementasikan manual dengan NumPy sesuai ketentuan. Library `scikit-learn` hanya dipakai pada sel **Bonus** untuk perbandingan.

## Ringkasan Hasil

### Bagian A — K-Means Clustering (Kopi)

- **K terpilih: 4**, karena elbow method (penurunan inertia mulai landai setelah K=4) dan silhouette score tertinggi (0,6325) sama-sama menunjuk K=4.
- Inertia K=1..8: 240,0000; 111,9640; 50,1616; **23,6910**; 18,7274; 15,0497; 13,1799; 11,7568.
- Silhouette score K=2..8: 0,5172; 0,5891; **0,6325**; 0,5627; 0,5163; 0,5306; 0,4490.
- Sensitivitas inisialisasi (Soal A2): 9 dari 10 `random_state` menghasilkan inertia 23,6910, sedangkan `random_state=13` terjebak di local minimum dengan inertia 45,3295; `kmeans_best` (10 inisialisasi) berhasil memilih inertia terkecil.
- Profil cluster (satuan asli):

| Cluster | Nama | Rata-rata Kunjungan | Rata-rata Belanja (ribu Rp) | Jumlah |
|---|---|---|---|---|
| C0 | Pelanggan jarang & hemat | 4,47 | 47,37 | 30 |
| C1 | Pelanggan reguler | 13,87 | 75,81 | 31 |
| C2 | Pelanggan harian hemat | 21,80 | 27,91 | 35 |
| C3 | Pelanggan premium | 10,33 | 121,79 | 24 |

- Prediksi pelanggan baru (Soal A5): P1→C2, P2→C0, P3→C3, P4→C1, P5→C3. Paling meragukan: **P5** (jarak ke C3 = 0,833 vs C1 = 1,002; selisih 0,169).

### Bagian B — PCA + K-Means (Smartphone)

- Explained variance ratio: PC1 **44,52%**, PC2 **34,43%**, PC3 6,86%, PC4 5,43%, PC5 4,60%, PC6 2,28%, PC7 1,88%.
- Dua komponen menyimpan **78,95%** informasi; dibutuhkan **3 komponen** untuk mencapai minimal 80% (85,81%).
- PC1 = sumbu harga/kelas & performa (Harga, RAM, Storage, Kamera dominan positif); PC2 = sumbu ukuran fisik & baterai (Berat, Baterai, Layar dominan positif).
- K-Means pada `X_pca`: **K=4**, inertia **57,9853**, silhouette score **0,7091**.
- K-Means pada 7 fitur scaled (tanpa PCA): silhouette score 0,5234. Setelah penomoran cluster diselaraskan, hanya **3 smartphone (2,5%)** yang berpindah cluster (3 unit flagship bergeser ke mid-range seimbang).
- Segmen hasil profiling: **C0 Entry-level (HP murah)** (30), **C1 Mid-range baterai jumbo** (30), **C2 Flagship kamera** (27), **C3 Mid-range seimbang** (33).
- Prediksi smartphone baru (scaling → PCA → KMeans): H1→C0 (Entry-level), H2→C2 (Flagship kamera), H3→C1 (Mid-range baterai jumbo), H4→C3 (Mid-range seimbang).

### Bagian C — Q-Learning (Labirin 7×9)

- Random agent (1000 episode, maksimal 100 langkah): **goal 56**, **hole 917**, **time out 27**; rata-rata 31,72 langkah dan total reward -55,28 per episode.
- Modifikasi sel lumpur `M`: reward -10, tidak terminal (uji dari (2,1) aksi `down` → `next_state=(3,1)`, `reward=-10`, `done=False`).
- Q-Learning (`alpha=0.1`, `gamma=0.9`, `epsilon=1.0`, `epsilon_decay=0.99`, `epsilon_min=0.05`, 500 episode):
  - Rata-rata total reward 50 episode pertama **-48,90**, 50 episode terakhir **+9,40**.
  - Agent hampir selalu mencapai goal mulai sekitar episode 151 (47/50 goal); jendela 50 episode yang 100% goal pertama mulai episode 172.
  - Policy optimal: 10 langkah, total reward **+11**, **tidak melewati lumpur**.
  - Q-value di S: up -2,927; **down 1,623**; left -1,825; right -4,500 → aksi terbaik `down`.
  - Q-value di atas lumpur (2,1): up -1,048; down -5,866; left -0,288; **right 5,943** → aksi terbaik `right` (menghindari lumpur).
- Eksperimen reward lumpur (Soal C5):

| Reward lumpur | Langkah | Melewati lumpur | Total reward |
|---|---|---|---|
| -1 | 8 | Ya | 13 |
| -2 | 8 | Ya | 12 |
| -5 | 10 | Tidak | 11 |
| -10 | 10 | Tidak | 11 |

- Break-even kedua jalur: **reward lumpur -3** (14 + r = 11). Dengan 5 `random_state` (5–9), 4 seed memilih jalur memutar dan 1 seed memilih jalur lumpur; keduanya sama-sama optimal dengan total reward 11.
- Eksperimen hyperparameter (Soal C6):
  - `alpha=0.01`: rata-rata 50 episode terakhir -11,36; 181 kali jatuh ke lubang; jalur timeout (gagal mencapai goal). `alpha=0.1`: 9,40; 103 lubang; jalur optimal 10 langkah reward 11. `alpha=0.5`: 9,46; 75 lubang; jalur optimal.
  - `epsilon_decay=0.9`: 8,62; 38 lubang; jalur optimal. `0.99`: 9,40; 103 lubang; jalur optimal. `0.999`: -20,02; 339 lubang; jalur greedy tetap optimal (10 langkah, reward 11) meskipun reward training rendah karena eksplorasi masih tinggi.

### Bagian D — Pemahaman Konsep

Jawaban D1–D5 ditulis pada sel markdown notebook, membahas perbedaan supervised/unsupervised/reinforcement learning, alasan inertia tidak bisa dipakai memilih K dan kelebihan silhouette score, informasi yang hilang akibat PCA, dilema exploration–exploitation, serta dampak perubahan desain reward.

### Bonus — Perbandingan dengan scikit-learn

- Bagian A: inertia (23,6910) dan silhouette score (0,6325) identik; partisi cluster sama, hanya penomoran label berbeda.
- Bagian B: explained variance ratio identik (selisih maksimum ≈ 7×10⁻¹⁷); loading identik setelah tanda diselaraskan (sklearn dapat memberi tanda berlawanan karena ambiguitas tanda SVD); inertia (57,9853) dan silhouette score (0,7091) pada `X_pca` identik; silhouette K-Means 7 fitur sama-sama 0,5234; partisi cluster sama dengan penomoran berbeda.
- Perbedaan yang muncul hanya permutasi nomor cluster, ambiguitas tanda loading PCA, dan selisih floating point sangat kecil (eigendecomposition vs SVD).

## Cara Menjalankan

```bash
pip install numpy pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace tugas_UAS.ipynb
```

Atau buka `tugas_UAS.ipynb` di Jupyter Notebook/JupyterLab lalu pilih **Run All**.
