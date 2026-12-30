
### Kesimpulan Eksperimen TerraScope

Berdasarkan hasil eksperimen klasifikasi jenis tanah
menggunakan dataset Soil Data V3, kedua model telah
dilatih dan dievaluasi menggunakan pembagian dataset
yang sama.

**Custom CNN** memperoleh testing accuracy sebesar
**77.77%** dengan macro
F1-score sebesar **76.20%**.

**MobileNetV2** memperoleh testing accuracy sebesar
**95.14%** dengan
macro F1-score sebesar
**95.01%**.

Model dengan testing accuracy tertinggi adalah
**MobileNetV2**, dengan selisih accuracy
kedua model sebesar **17.37**
poin persentase.

Model dengan macro F1-score tertinggi adalah
**MobileNetV2**.

Berdasarkan efisiensi komputasi, model dengan waktu
inference tercepat pada pengujian batch adalah
**Custom CNN**, sedangkan model dengan ukuran
file terkecil adalah **Custom CNN**.

Berdasarkan validation loss terendah, model yang
dipilih sebagai model utama TerraScope adalah
**MobileNetV2**.

Kedua model telah disimpan dalam format PyTorch
state dictionary dan berhasil diuji kembali melalui
proses model loading.

Visualisasi Grad-CAM digunakan sebagai pendukung
interpretasi area citra yang berkontribusi terhadap
prediksi model.

Hasil eksperimen ini menjadi dasar pengembangan
aplikasi TerraScope menggunakan Flask sebagai
website klasifikasi dan Streamlit sebagai dashboard
analisis model.
