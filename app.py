from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model dan scaler
try:
    model = joblib.load('credit_risk_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✓ Model dan scaler berhasil dimuat")
except Exception as e:
    print(f"✗ Error memuat model: {e}")
    model = None
    scaler = None

# Daftar fitur sesuai urutan training
FEATURE_NAMES = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
]

@app.route('/')
def home():
    """Halaman utama"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk prediksi"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model belum dimuat. Pastikan file model tersedia.'
            }), 500
        
        # Ambil data dari form
        data = request.form
        
        # Ekstrak fitur sesuai urutan
        features = []
        for feature in FEATURE_NAMES:
            value = float(data.get(feature, 0))
            features.append(value)
        
        # Konversi ke array numpy
        features_array = np.array(features).reshape(1, -1)
        
        # Scaling
        features_scaled = scaler.transform(features_array)
        
        # Prediksi
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        # Interpretasi hasil
        if prediction == 1:
            result = "BERISIKO GAGAL BAYAR"
            risk_level = "TINGGI"
            recommendation = "Nasabah ini memiliki risiko tinggi gagal bayar. Disarankan untuk melakukan verifikasi tambahan atau memberikan limit kredit yang lebih rendah."
            color = "danger"
        else:
            result = "TIDAK BERISIKO"
            risk_level = "RENDAH"
            recommendation = "Nasabah ini memiliki risiko rendah gagal bayar. Profil kredit cukup baik untuk disetujui."
            color = "success"
        
        # Response
        response = {
            'success': True,
            'prediction': result,
            'risk_level': risk_level,
            'probability_no_default': round(probability[0] * 100, 2),
            'probability_default': round(probability[1] * 100, 2),
            'recommendation': recommendation,
            'color': color,
            'customer_data': {
                'limit_bal': f"Rp {float(data.get('LIMIT_BAL', 0)):,.0f}",
                'age': int(float(data.get('AGE', 0))),
                'sex': 'Laki-laki' if int(float(data.get('SEX', 1))) == 1 else 'Perempuan',
                'education': get_education_label(int(float(data.get('EDUCATION', 0)))),
                'marriage': get_marriage_label(int(float(data.get('MARRIAGE', 0))))
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        }), 400

def get_education_label(code):
    """Konversi kode pendidikan ke label"""
    education_map = {
        0: 'Lainnya',
        1: 'Pascasarjana',
        2: 'Universitas',
        3: 'SMA',
        4: 'Lainnya',
        5: 'Lainnya',
        6: 'Lainnya'
    }
    return education_map.get(code, 'Tidak Diketahui')

def get_marriage_label(code):
    """Konversi kode status pernikahan ke label"""
    marriage_map = {
        0: 'Lainnya',
        1: 'Menikah',
        2: 'Lajang',
        3: 'Lainnya'
    }
    return marriage_map.get(code, 'Tidak Diketahui')

@app.route('/about')
def about():
    """Halaman tentang aplikasi"""
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)