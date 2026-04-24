from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import re
import tldextract
from urllib.parse import urlparse
import numpy as np
import time
from datetime import datetime
import os

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app, resources={r"/*": {"origins": "*"}})

class URLPhishingDetector:
    """URL-based phishing detector using trained Random Forest model"""
    
    def __init__(self, model_path='models/phishing_model.pkl', 
                 features_path='models/feature_columns.pkl',
                 scaler_path='models/scaler.pkl'):
        """Initialize the detector with trained model"""
        print("🔧 Loading trained ML model...")
        
        # Get absolute paths
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, model_path)
        features_path = os.path.join(base_dir, features_path)
        scaler_path = os.path.join(base_dir, scaler_path)
        
        try:
            self.model = joblib.load(model_path)
            self.feature_columns = joblib.load(features_path)
            self.scaler = joblib.load(scaler_path)
            print("✅ ML Model loaded successfully!")
            print(f"📊 Features: {len(self.feature_columns)}")
            self.model_loaded = True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
            self.feature_columns = []
            self.scaler = None
            self.model_loaded = False
    
    def extract_features(self, url):
        """Extract the same features used during training"""
        features = {}
        
        try:
            if not url or not isinstance(url, str):
                url = ""
            
            if not url.startswith(('http://', 'https://')):
                url = 'http://' + url
            
            parsed = urlparse(url)
            domain = parsed.netloc or parsed.path.split('/')[0]
            
            # Basic features
            features['url_length'] = min(len(url), 500) / 500
            features['domain_length'] = min(len(domain), 100) / 100
            features['num_dots'] = min(url.count('.'), 10) / 10
            features['num_hyphens'] = min(url.count('-'), 10) / 10
            features['num_slashes'] = min(url.count('/'), 20) / 20
            features['num_digits'] = min(sum(c.isdigit() for c in url), 20) / 20
            features['num_question_marks'] = min(url.count('?'), 5) / 5
            features['num_and_symbols'] = min(url.count('&'), 10) / 10
            features['num_equal_symbols'] = min(url.count('='), 10) / 10
            
            # HTTPS check
            features['has_https'] = 1 if url.startswith('https') else 0
            
            # Suspicious patterns
            features['has_ip'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', url) else 0
            features['has_at_symbol'] = 1 if '@' in url else 0
            features['has_double_slash'] = 1 if '//' in url[7:] else 0
            
            # Typosquatting indicators
            typosquatting_score = 0
            url_lower = url.lower()
            common_brands = ['google', 'facebook', 'amazon', 'microsoft', 'apple', 
                            'netflix', 'twitter', 'linkedin', 'github', 'paypal']
            
            for brand in common_brands:
                if brand in url_lower:
                    if any(pattern in url_lower for pattern in [f'{brand[:4]}0{brand[4:]}', 
                                                                f'{brand[:3]}00{brand[3:]}',
                                                                f'{brand[:5]}1{brand[5:]}',
                                                                f'{brand[:4]}rn{brand[4:]}']):
                        typosquatting_score = 1
                        break
            
            features['typosquatting'] = typosquatting_score
            
            # Suspicious TLD
            try:
                extracted = tldextract.extract(url)
                suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.xyz', '.top', '.club']
                features['suspicious_tld'] = 1 if extracted.suffix and f'.{extracted.suffix}' in suspicious_tlds else 0
            except:
                features['suspicious_tld'] = 0
            
            # Path features
            path = parsed.path
            features['has_login_keyword'] = 1 if any(kw in path.lower() for kw in ['login', 'signin', 'verify', 'secure', 'account']) else 0
            
            # Multiple subdomains
            try:
                extracted = tldextract.extract(url)
                subdomain_count = len(extracted.subdomain.split('.')) if extracted.subdomain else 0
                features['many_subdomains'] = 1 if subdomain_count > 2 else 0
            except:
                features['many_subdomains'] = 0
            
            # Entropy
            if len(url) > 0:
                char_counts = {}
                for char in url:
                    char_counts[char] = char_counts.get(char, 0) + 1
                entropy = -sum((count/len(url)) * np.log2(count/len(url)) 
                              for count in char_counts.values()) if char_counts else 0
                features['entropy'] = min(entropy / 5, 1)
            else:
                features['entropy'] = 0
            
            # Additional indicators
            features['has_paypal_keywords'] = 1 if any(kw in url_lower for kw in ['paypal', 'pay-pal']) else 0
            features['has_banking_keywords'] = 1 if any(kw in url_lower for kw in ['bank', 'banking']) else 0
            features['shortened_url'] = 1 if any(shortener in url_lower for shortener in ['bit.ly', 'tinyurl', 'goo.gl']) else 0
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            features = {
                'url_length': 0.5, 'domain_length': 0.5, 'num_dots': 0.5,
                'num_hyphens': 0.5, 'num_slashes': 0.5, 'num_digits': 0.5,
                'num_question_marks': 0, 'num_and_symbols': 0, 'num_equal_symbols': 0,
                'has_https': 0, 'has_ip': 0, 'has_at_symbol': 0, 'has_double_slash': 0,
                'typosquatting': 0, 'suspicious_tld': 0, 'has_login_keyword': 0,
                'many_subdomains': 0, 'entropy': 0.5, 'has_paypal_keywords': 0,
                'has_banking_keywords': 0, 'shortened_url': 0
            }
        
        return features
    
    def predict(self, url):
        """Predict if a URL is phishing or legitimate"""
        if not self.model_loaded:
            return {
                'is_phishing': False,
                'risk_score': 0,
                'confidence': 0,
                'threat_level': 'Unknown',
                'prediction_label': 'Error',
                'analysis_details': ['Model not loaded. Please train the model first.']
            }
        
        try:
            features = self.extract_features(url)
            
            # Build feature vector
            feature_vector = []
            for col in self.feature_columns:
                feature_vector.append(features.get(col, 0))
            
            # Scale features
            if self.scaler:
                feature_scaled = self.scaler.transform([feature_vector])
            else:
                feature_scaled = [feature_vector]
            
            # Get prediction
            prediction = self.model.predict(feature_scaled)[0]
            probability = self.model.predict_proba(feature_scaled)[0]
            
            if prediction == 1:
                risk_score = probability[1] * 100
                confidence = probability[1] * 100
                is_phishing = True
                threat_level = "High" if risk_score > 70 else "Medium" if risk_score > 40 else "Low"
            else:
                risk_score = probability[0] * 100
                confidence = probability[0] * 100
                is_phishing = False
                threat_level = "Low"
            
            # Generate analysis details
            analysis_details = []
            
            if features['url_length'] > 0.8:
                analysis_details.append("⚠️ URL is unusually long")
            elif features['url_length'] < 0.2:
                analysis_details.append("✓ URL length is normal")
            
            if features['has_https'] == 1:
                analysis_details.append("✓ HTTPS encryption is enabled")
            else:
                analysis_details.append("⚠️ No HTTPS encryption - data transmission is not secure")
            
            if features['has_ip'] == 1:
                analysis_details.append("⚠️ URL contains IP address instead of domain name")
            
            if features['has_at_symbol'] == 1:
                analysis_details.append("⚠️ Contains @ symbol - possible redirection trick")
            
            if features['typosquatting'] == 1:
                analysis_details.append("⚠️ Domain appears to be typosquatting (similar to popular brand)")
            
            if features['suspicious_tld'] == 1:
                analysis_details.append("⚠️ Using suspicious top-level domain (often used for phishing)")
            
            if features['has_login_keyword'] == 1:
                analysis_details.append("⚠️ Contains login/verification keywords in URL")
            
            if features['many_subdomains'] == 1:
                analysis_details.append("⚠️ Multiple subdomains - attempt to appear legitimate")
            
            if features['shortened_url'] == 1:
                analysis_details.append("⚠️ URL shortener detected - destination is hidden")
            
            if len(analysis_details) == 0:
                if is_phishing:
                    analysis_details.append("⚠️ URL contains phishing indicators")
                else:
                    analysis_details.append("✓ No phishing indicators detected")
            
            return {
                'is_phishing': is_phishing,
                'risk_score': round(risk_score, 2),
                'confidence': round(confidence, 2),
                'threat_level': threat_level,
                'prediction_label': 'Phishing' if is_phishing else 'Legitimate',
                'analysis_details': analysis_details
            }
        except Exception as e:
            print(f"Prediction error: {e}")
            return {
                'is_phishing': False,
                'risk_score': 0,
                'confidence': 0,
                'threat_level': 'Unknown',
                'prediction_label': 'Error',
                'analysis_details': [f'Prediction error: {str(e)}']
            }

# Initialize detector
print("="*60)
print("🚀 Phishing Detection API Starting...")
print("="*60)

detector = URLPhishingDetector()

@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory('static', 'index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model_loaded,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_url():
    """Analyze a single URL for phishing detection"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
            
        url = data.get('url', '')
        
        if not url:
            return jsonify({'error': 'No URL provided'}), 400
        
        # Normalize URL
        original_url = url
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        print(f"🔍 Analyzing URL: {url}")
        
        start_time = time.time()
        prediction = detector.predict(url)
        analysis_time = time.time() - start_time
        
        response = {
            'success': True,
            'url': original_url,
            'normalized_url': url,
            'prediction': prediction,
            'timestamp': datetime.now().isoformat(),
            'analysis_time': round(analysis_time, 3)
        }
        
        print(f"✅ Analysis complete: {prediction['prediction_label']} (Risk: {prediction['risk_score']}%)")
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    if detector.model_loaded:
        print(f"\n✅ Model loaded successfully!")
        print(f"📊 Features: {len(detector.feature_columns)}")
        print(f"\n🌐 Server Running on: http://localhost:5000")
        print("="*60 + "\n")
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("\n❌ Cannot start API - Model not available")
        print("Please run training script first: python train_model.py")
        print("="*60 + "\n")
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import re
import tldextract
from urllib.parse import urlparse
import numpy as np
import time
from datetime import datetime
import os

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app, resources={r"/*": {"origins": "*"}})

class URLPhishingDetector:
    """URL-based phishing detector using trained Random Forest model"""
    
    def __init__(self, model_path='models/phishing_model.pkl', 
                 features_path='models/feature_columns.pkl',
                 scaler_path='models/scaler.pkl'):
        """Initialize the detector with trained model"""
        print("🔧 Loading trained ML model...")
        
        # Get absolute paths
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, model_path)
        features_path = os.path.join(base_dir, features_path)
        scaler_path = os.path.join(base_dir, scaler_path)
        
        try:
            self.model = joblib.load(model_path)
            self.feature_columns = joblib.load(features_path)
            self.scaler = joblib.load(scaler_path)
            print("✅ ML Model loaded successfully!")
            print(f"📊 Features: {len(self.feature_columns)}")
            self.model_loaded = True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
            self.feature_columns = []
            self.scaler = None
            self.model_loaded = False
    
    def extract_features(self, url):
        """Extract the same features used during training"""
        features = {}
        
        try:
            if not url or not isinstance(url, str):
                url = ""
            
            if not url.startswith(('http://', 'https://')):
                url = 'http://' + url
            
            parsed = urlparse(url)
            domain = parsed.netloc or parsed.path.split('/')[0]
            
            # Basic features
            features['url_length'] = min(len(url), 500) / 500
            features['domain_length'] = min(len(domain), 100) / 100
            features['num_dots'] = min(url.count('.'), 10) / 10
            features['num_hyphens'] = min(url.count('-'), 10) / 10
            features['num_slashes'] = min(url.count('/'), 20) / 20
            features['num_digits'] = min(sum(c.isdigit() for c in url), 20) / 20
            features['num_question_marks'] = min(url.count('?'), 5) / 5
            features['num_and_symbols'] = min(url.count('&'), 10) / 10
            features['num_equal_symbols'] = min(url.count('='), 10) / 10
            
            # HTTPS check
            features['has_https'] = 1 if url.startswith('https') else 0
            
            # Suspicious patterns
            features['has_ip'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', url) else 0
            features['has_at_symbol'] = 1 if '@' in url else 0
            features['has_double_slash'] = 1 if '//' in url[7:] else 0
            
            # Typosquatting indicators
            typosquatting_score = 0
            url_lower = url.lower()
            common_brands = ['google', 'facebook', 'amazon', 'microsoft', 'apple', 
                            'netflix', 'twitter', 'linkedin', 'github', 'paypal']
            
            for brand in common_brands:
                if brand in url_lower:
                    if any(pattern in url_lower for pattern in [f'{brand[:4]}0{brand[4:]}', 
                                                                f'{brand[:3]}00{brand[3:]}',
                                                                f'{brand[:5]}1{brand[5:]}',
                                                                f'{brand[:4]}rn{brand[4:]}']):
                        typosquatting_score = 1
                        break
            
            features['typosquatting'] = typosquatting_score
            
            # Suspicious TLD
            try:
                extracted = tldextract.extract(url)
                suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.xyz', '.top', '.club']
                features['suspicious_tld'] = 1 if extracted.suffix and f'.{extracted.suffix}' in suspicious_tlds else 0
            except:
                features['suspicious_tld'] = 0
            
            # Path features
            path = parsed.path
            features['has_login_keyword'] = 1 if any(kw in path.lower() for kw in ['login', 'signin', 'verify', 'secure', 'account']) else 0
            
            # Multiple subdomains
            try:
                extracted = tldextract.extract(url)
                subdomain_count = len(extracted.subdomain.split('.')) if extracted.subdomain else 0
                features['many_subdomains'] = 1 if subdomain_count > 2 else 0
            except:
                features['many_subdomains'] = 0
            
            # Entropy
            if len(url) > 0:
                char_counts = {}
                for char in url:
                    char_counts[char] = char_counts.get(char, 0) + 1
                entropy = -sum((count/len(url)) * np.log2(count/len(url)) 
                              for count in char_counts.values()) if char_counts else 0
                features['entropy'] = min(entropy / 5, 1)
            else:
                features['entropy'] = 0
            
            # Additional indicators
            features['has_paypal_keywords'] = 1 if any(kw in url_lower for kw in ['paypal', 'pay-pal']) else 0
            features['has_banking_keywords'] = 1 if any(kw in url_lower for kw in ['bank', 'banking']) else 0
            features['shortened_url'] = 1 if any(shortener in url_lower for shortener in ['bit.ly', 'tinyurl', 'goo.gl']) else 0
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            features = {
                'url_length': 0.5, 'domain_length': 0.5, 'num_dots': 0.5,
                'num_hyphens': 0.5, 'num_slashes': 0.5, 'num_digits': 0.5,
                'num_question_marks': 0, 'num_and_symbols': 0, 'num_equal_symbols': 0,
                'has_https': 0, 'has_ip': 0, 'has_at_symbol': 0, 'has_double_slash': 0,
                'typosquatting': 0, 'suspicious_tld': 0, 'has_login_keyword': 0,
                'many_subdomains': 0, 'entropy': 0.5, 'has_paypal_keywords': 0,
                'has_banking_keywords': 0, 'shortened_url': 0
            }
        
        return features
    
    def predict(self, url):
        """Predict if a URL is phishing or legitimate"""
        if not self.model_loaded:
            return {
                'is_phishing': False,
                'risk_score': 0,
                'confidence': 0,
                'threat_level': 'Unknown',
                'prediction_label': 'Error',
                'analysis_details': ['Model not loaded. Please train the model first.']
            }
        
        try:
            features = self.extract_features(url)
            
            # Build feature vector
            feature_vector = []
            for col in self.feature_columns:
                feature_vector.append(features.get(col, 0))
            
            # Scale features
            if self.scaler:
                feature_scaled = self.scaler.transform([feature_vector])
            else:
                feature_scaled = [feature_vector]
            
            # Get prediction
            prediction = self.model.predict(feature_scaled)[0]
            probability = self.model.predict_proba(feature_scaled)[0]
            
            if prediction == 1:
                risk_score = probability[1] * 100
                confidence = probability[1] * 100
                is_phishing = True
                threat_level = "High" if risk_score > 70 else "Medium" if risk_score > 40 else "Low"
            else:
                risk_score = probability[0] * 100
                confidence = probability[0] * 100
                is_phishing = False
                threat_level = "Low"
            
            # Generate analysis details
            analysis_details = []
            
            if features['url_length'] > 0.8:
                analysis_details.append("⚠️ URL is unusually long")
            elif features['url_length'] < 0.2:
                analysis_details.append("✓ URL length is normal")
            
            if features['has_https'] == 1:
                analysis_details.append("✓ HTTPS encryption is enabled")
            else:
                analysis_details.append("⚠️ No HTTPS encryption - data transmission is not secure")
            
            if features['has_ip'] == 1:
                analysis_details.append("⚠️ URL contains IP address instead of domain name")
            
            if features['has_at_symbol'] == 1:
                analysis_details.append("⚠️ Contains @ symbol - possible redirection trick")
            
            if features['typosquatting'] == 1:
                analysis_details.append("⚠️ Domain appears to be typosquatting (similar to popular brand)")
            
            if features['suspicious_tld'] == 1:
                analysis_details.append("⚠️ Using suspicious top-level domain (often used for phishing)")
            
            if features['has_login_keyword'] == 1:
                analysis_details.append("⚠️ Contains login/verification keywords in URL")
            
            if features['many_subdomains'] == 1:
                analysis_details.append("⚠️ Multiple subdomains - attempt to appear legitimate")
            
            if features['shortened_url'] == 1:
                analysis_details.append("⚠️ URL shortener detected - destination is hidden")
            
            if len(analysis_details) == 0:
                if is_phishing:
                    analysis_details.append("⚠️ URL contains phishing indicators")
                else:
                    analysis_details.append("✓ No phishing indicators detected")
            
            return {
                'is_phishing': is_phishing,
                'risk_score': round(risk_score, 2),
                'confidence': round(confidence, 2),
                'threat_level': threat_level,
                'prediction_label': 'Phishing' if is_phishing else 'Legitimate',
                'analysis_details': analysis_details
            }
        except Exception as e:
            print(f"Prediction error: {e}")
            return {
                'is_phishing': False,
                'risk_score': 0,
                'confidence': 0,
                'threat_level': 'Unknown',
                'prediction_label': 'Error',
                'analysis_details': [f'Prediction error: {str(e)}']
            }

# Initialize detector
print("="*60)
print("🚀 Phishing Detection API Starting...")
print("="*60)

detector = URLPhishingDetector()

@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory('static', 'index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model_loaded,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_url():
    """Analyze a single URL for phishing detection"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
            
        url = data.get('url', '')
        
        if not url:
            return jsonify({'error': 'No URL provided'}), 400
        
        # Normalize URL
        original_url = url
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        print(f"🔍 Analyzing URL: {url}")
        
        start_time = time.time()
        prediction = detector.predict(url)
        analysis_time = time.time() - start_time
        
        response = {
            'success': True,
            'url': original_url,
            'normalized_url': url,
            'prediction': prediction,
            'timestamp': datetime.now().isoformat(),
            'analysis_time': round(analysis_time, 3)
        }
        
        print(f"✅ Analysis complete: {prediction['prediction_label']} (Risk: {prediction['risk_score']}%)")
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    if detector.model_loaded:
        print(f"\n✅ Model loaded successfully!")
        print(f"📊 Features: {len(detector.feature_columns)}")
        print(f"\n🌐 Server Running on: http://localhost:5000")
        print("="*60 + "\n")
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("\n❌ Cannot start API - Model not available")
        print("Please run training script first: python train_model.py")
        print("="*60 + "\n")
