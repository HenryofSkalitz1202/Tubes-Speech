import numpy as np
import os
import glob
from scipy.io import wavfile
from python_speech_features import mfcc, delta
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from collections import defaultdict
import warnings

# Mengabaikan peringatan dari pembacaan file WAV yang mungkin tidak sempurna
warnings.filterwarnings('ignore', category=wavfile.WavFileWarning)

# --- KONFIGURASI ---
BASE_DIR = 'Tubes Speech'
TRAIN_DIR = os.path.join(BASE_DIR, 'training')
TEST_DIR = os.path.join(BASE_DIR, 'testing')
VOWELS = ['a', 'i', 'u', 'e', 'o']

# --- FUNGSI UTAMA ---

def extract_features(audio_path):
    """
    Mengekstrak fitur MFCC 39 dimensi dari file audio.
    (13 MFCC + 13 Delta + 13 Delta-Delta)
    """
    try:
        samplerate, signal = wavfile.read(audio_path)
        
        # Ekstraksi MFCC dasar (13 dimensi)
        mfcc_feat = mfcc(signal, samplerate, nfft=1200)
        
        # Ekstraksi Delta (13 dimensi)
        delta_feat = delta(mfcc_feat, 2)
        
        # Ekstraksi Delta-Delta (13 dimensi)
        delta_delta_feat = delta(delta_feat, 2)
        
        # Gabungkan menjadi 39 dimensi
        combined_features = np.hstack((mfcc_feat, delta_feat, delta_delta_feat))
        
        return combined_features
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def create_generalized_templates():
    """
    Membuat template rata-rata (generalized) untuk setiap vokal dari data training.
    """
    templates = {}
    print("--- Membuat Generalized Templates ---")
    
    for vowel in VOWELS:
        print(f"Memproses template untuk vokal: '{vowel}'")
        vowel_features_list = []
        
        # Kumpulkan fitur dari semua speaker untuk vokal saat ini
        for speaker_dir in sorted(glob.glob(os.path.join(TRAIN_DIR, 'speaker*'))):
            audio_file = os.path.join(speaker_dir, f'{vowel}.wav')
            if os.path.exists(audio_file):
                features = extract_features(audio_file)
                if features is not None:
                    vowel_features_list.append(features)
        
        if not vowel_features_list:
            print(f"  > Tidak ada data training ditemukan untuk vokal '{vowel}'")
            continue

        # Pilih rekaman pertama sebagai referensi untuk penyelarasan
        reference_template = vowel_features_list[0]
        aligned_features_sum = np.zeros_like(reference_template)
        count = 0

        # Selaraskan semua fitur ke template referensi menggunakan DTW
        for features in vowel_features_list:
            distance, path = fastdtw(reference_template, features, dist=euclidean)
            
            # Buat sekuens yang sudah diselaraskan (warped)
            warped_features = np.array([features[j] for i, j in path])
            
            # Jika panjangnya tidak cocok (jarang terjadi tapi mungkin), sesuaikan
            if warped_features.shape[0] == aligned_features_sum.shape[0]:
                aligned_features_sum += warped_features
                count += 1
        
        # Hitung rata-rata
        if count > 0:
            average_template = aligned_features_sum / count
            templates[vowel] = average_template
            print(f"  > Template untuk '{vowel}' berhasil dibuat.")

    return templates

def recognize_vowel(test_features, templates):
    """
    Mengenali vokal dengan mencari jarak DTW terkecil ke setiap template.
    """
    min_distance = float('inf')
    recognized_vowel = None
    
    for vowel, template_features in templates.items():
        distance, _ = fastdtw(test_features, template_features, dist=euclidean)
        if distance < min_distance:
            min_distance = distance
            recognized_vowel = vowel
            
    return recognized_vowel

def run_test_scenario(scenario_path, templates):
    """
    Menjalankan pengujian untuk skenario tertentu (closed_set atau open_set).
    """
    correct_predictions = 0
    total_samples = 0
    
    print(f"\n--- Menguji Skenario: {os.path.basename(scenario_path)} ---")
    
    for speaker_dir in sorted(glob.glob(os.path.join(scenario_path, 'speaker*'))):
        speaker_name = os.path.basename(speaker_dir)
        for audio_file in glob.glob(os.path.join(speaker_dir, '*.wav')):
            actual_vowel = os.path.splitext(os.path.basename(audio_file))[0]
            
            if actual_vowel not in VOWELS:
                continue

            total_samples += 1
            test_features = extract_features(audio_file)
            
            if test_features is not None:
                predicted_vowel = recognize_vowel(test_features, templates)
                is_correct = "BENAR" if predicted_vowel == actual_vowel else "SALAH"
                print(f"  > [{speaker_name}] File: {actual_vowel}.wav -> Prediksi: {predicted_vowel} ({is_correct})")
                
                if predicted_vowel == actual_vowel:
                    correct_predictions += 1
            else:
                 print(f"  > Gagal memproses file: {audio_file}")
    
    accuracy = (correct_predictions / total_samples) * 100 if total_samples > 0 else 0
    return accuracy

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Membuat template dari data training
    generalized_templates = create_generalized_templates()
    
    if not generalized_templates:
        print("\nTidak ada template yang bisa dibuat. Pastikan struktur folder dan file training sudah benar.")
    else:
        # 2. Menjalankan skenario pengujian
        closed_set_path = os.path.join(TEST_DIR, 'closed_set')
        open_set_path = os.path.join(TEST_DIR, 'open_set')

        # Uji Skenario Closed-set
        closed_set_accuracy = run_test_scenario(closed_set_path, generalized_templates)
        
        # Uji Skenario Open-set
        open_set_accuracy = run_test_scenario(open_set_path, generalized_templates)
        
        # 3. Menampilkan hasil akhir
        average_accuracy = (closed_set_accuracy + open_set_accuracy) / 2
        
        print("\n--- HASIL AKURASI ---")
        print(f"Akurasi Skenario Closed-set (Speaker Sama): {closed_set_accuracy:.2f}%")
        print(f"Akurasi Skenario Open-set (Speaker Berbeda): {open_set_accuracy:.2f}%")
        print("--------------------------------------------------")
        print(f"Rata-rata Akurasi Total: {average_accuracy:.2f}%")