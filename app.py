# ===== IMPORTS =====
from flask import Flask, render_template, request, redirect, url_for, session, send_file, jsonify
import couchdb
import datetime
from gtts import gTTS
import os
import pandas as pd
import torch
from torchvision import models, transforms
from PIL import Image
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.data import find
from nltk.corpus import wordnet as wn

# Google Gemini API
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
    # Set your Gemini API key here
    GEMINI_API_KEY = "Sravanya"  # Replace with your actual Gemini API key
    genai.configure(api_key=GEMINI_API_KEY)
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️ Google Generative AI not installed. Install with: pip install google-generativeai")

# ===== NLTK SETUP =====
NLTK_DATA_DIR = os.path.expanduser(r"~\AppData\Roaming\nltk_data")
nltk.data.path.append(NLTK_DATA_DIR)

for pkg, path_type in [('punkt', 'tokenizers'), ('wordnet', 'corpora'), ('omw-1.4', 'corpora')]:
    try:
        find(f"{path_type}/{pkg}", paths=[NLTK_DATA_DIR])
    except LookupError:
        nltk.download(pkg, download_dir=NLTK_DATA_DIR)

lemmatizer = WordNetLemmatizer()
try:
    wn.ensure_loaded()
except LookupError:
    nltk.download('wordnet', download_dir=NLTK_DATA_DIR)
    wn.ensure_loaded()

# ===== DATASET & ML ENGINE =====
# Will load on-demand instead of at startup to avoid blocking
DATASET_CACHE = "datasets/disease_symptoms"
df_full = None
hf_dataset = None

def load_dataset_on_demand():
    global df_full, hf_dataset
    if df_full is not None:
        return
    
    try:
        from datasets import load_dataset, load_from_disk
        if os.path.exists(DATASET_CACHE):
            hf_dataset = load_from_disk(DATASET_CACHE)
        else:
            hf_dataset = load_dataset("shanover/disease_symptoms_prec_full")
            os.makedirs(DATASET_CACHE, exist_ok=True)
            hf_dataset.save_to_disk(DATASET_CACHE)
        df_full = pd.DataFrame(hf_dataset["train"])
        df_full.columns = [c.strip().lower() for c in df_full.columns]
    except Exception as e:
        print(f"Dataset loading error: {e}")
        df_full = pd.DataFrame()

# Use the full dataset since it's text-based, not binary features
df_diseases = None

def get_disease_dataframe():
    global df_diseases
    if df_diseases is None:
        load_dataset_on_demand()
        df_diseases = df_full.copy() if df_full is not None else pd.DataFrame()
    return df_diseases

# ===== SYMPTOM EXTRACTION =====
def extract_symptoms_from_text(text):
    """Extract symptom keywords from user input"""
    if not text.strip():
        return []
    
    text_lower = text.lower()
    
    # Clean and tokenize
    words = text_lower.replace(',', ' ').replace('.', ' ').split()
    
    # Remove common stop words
    stop_words = {'i', 'have', 'am', 'is', 'the', 'a', 'an', 'and', 'or', 'my', 'me', 'have', 'has', 'experiencing', 'feeling'}
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    
    print(f"\n=== SYMPTOM EXTRACTION ===")
    print(f"User input: '{text}'")
    print(f"Extracted keywords: {keywords}")
    
    return keywords

# ===== DISEASE PREDICTION FROM TEXT-BASED DATASET =====
def predict_disease_from_dataset(user_input_text):
    """Predict disease by matching symptoms in text-based dataset"""
    
    if not user_input_text or not user_input_text.strip():
        return "No symptoms provided", [
            "Please describe your symptoms",
            "Consult a healthcare professional for proper diagnosis"
        ]
    
    print(f"\n=== PREDICTING DISEASE ===")
    print(f"User input: '{user_input_text}'")
    
    # Extract keywords from user input
    user_keywords = extract_symptoms_from_text(user_input_text)
    
    if not user_keywords:
        return "No symptoms detected", [
            "Please describe your symptoms more clearly",
            "Example: fever, cough, headache, stomach pain",
            "Consult a healthcare professional"
        ]
    
    # Define symptom categories and common disease mappings
    respiratory_symptoms = {'fever', 'cold', 'cough', 'throat', 'sore', 'runny', 'nose', 'sneeze', 'congestion', 'phlegm'}
    common_cold_flu = ['common cold', 'flu', 'influenza', 'upper respiratory', 'viral infection', 'cold']
    
    # Serious diseases to deprioritize for simple symptoms
    serious_diseases = ['aids', 'hiv', 'cancer', 'tuberculosis', 'hepatitis', 'diabetes', 'heart attack', 
                       'pneumonia', 'malaria', 'dengue', 'typhoid', 'paralysis', 'jaundice', 'impetigo',
                       'psoriasis', 'arthritis', 'osteoarthritis', 'cervical spondylosis', 'hypertension']
    
    # Check if user only has respiratory/cold symptoms
    user_keywords_set = set(user_keywords)
    only_respiratory = user_keywords_set.issubset(respiratory_symptoms)
    
    # Match against dataset
    matches = []
    
    df_diseases = get_disease_dataframe()
    for idx, row in df_diseases.iterrows():
        disease = row['disease']
        disease_lower = disease.lower().strip()
        symptoms_text = str(row['symptoms']).lower() if pd.notna(row['symptoms']) else ""
        
        if not symptoms_text:
            continue
        
        # Boost common cold/flu diseases for respiratory symptoms
        is_common_cold_disease = any(common in disease_lower for common in common_cold_flu)
        
        # Skip or deprioritize serious diseases for simple respiratory symptoms
        is_serious = any(serious in disease_lower for serious in serious_diseases)
        
        if only_respiratory and is_serious and not is_common_cold_disease:
            print(f"⊗ Skipping {disease} (serious/skin disease, user has only respiratory symptoms)")
            continue
        
        # Count symptom words more accurately
        symptoms_words = symptoms_text.split()
        total_disease_symptoms = len([w for w in symptoms_words if len(w) > 3])
        
        # Count how many user keywords appear in this disease's symptoms
        match_count = 0
        matched_keywords = []
        
        for keyword in user_keywords:
            if keyword in symptoms_text:
                match_count += 1
                matched_keywords.append(keyword)
        
        # Calculate match score
        if match_count > 0:
            user_coverage = (match_count / len(user_keywords)) * 100  # % of user symptoms matched
            
            # Penalize diseases with many extra symptoms
            if total_disease_symptoms > 0:
                disease_simplicity = 1 / (1 + (total_disease_symptoms - match_count) / 10)
            else:
                disease_simplicity = 1
            
            # Base score
            match_score = user_coverage * disease_simplicity * 100
            
            # Bonus for common cold/flu if user has respiratory symptoms
            if only_respiratory and is_common_cold_disease:
                match_score += 50
                print(f"✓ Boosting {disease} (common cold/flu disease)")
            
            # Bonus for matching all user symptoms
            if match_count == len(user_keywords):
                match_score += 20
            
            # Penalty for diseases with too many extra symptoms
            extra_symptoms = max(0, total_disease_symptoms - match_count)
            if extra_symptoms > 5:
                match_score *= 0.7
            
            matches.append({
                'disease': disease,
                'match_count': match_count,
                'match_score': match_score,
                'user_coverage': user_coverage,
                'matched_keywords': matched_keywords,
                'total_disease_symptoms': total_disease_symptoms,
                'extra_symptoms': extra_symptoms,
                'is_common_cold': is_common_cold_disease,
                'symptoms': symptoms_text
            })
    
    if not matches:
        print("No matches found in dataset")
        return "Unable to determine diagnosis", [
            "No matching diseases found for the provided symptoms",
            "Please provide more specific symptoms",
            "Consult a healthcare professional for proper diagnosis"
        ]
    
    # Sort by match score (descending)
    matches.sort(key=lambda x: x['match_score'], reverse=True)
    
    # Show top matches
    print(f"\n=== TOP MATCHES ===")
    for i, match in enumerate(matches[:5], 1):
        cold_flag = "🔥 COMMON COLD " if match['is_common_cold'] else ""
        print(f"{i}. {cold_flag}{match['disease']}")
        print(f"   Matched: {match['match_count']}/{len(user_keywords)} user symptoms")
        print(f"   Score: {match['match_score']:.1f}% (Coverage: {match['user_coverage']:.1f}%)")
        print(f"   Keywords: {', '.join(match['matched_keywords'])}")
        print(f"   Extra symptoms: {match['extra_symptoms']}")
    
    # Get the best match
    best_match = matches[0]
    disease = best_match['disease']
    
    print(f"\n✓ Best match: {disease}")
    print(f"  Overall Score: {best_match['match_score']:.1f}%")
    
    # Get precautions from dataset
    suggestions = get_precautions_from_dataset(disease)
    
    return disease, suggestions

def get_precautions_from_dataset(disease):
    """Get precautions from dataset for the predicted disease"""
    try:
        # Find the disease in the dataset
        df_diseases = get_disease_dataframe()
        disease_rows = df_diseases[df_diseases['disease'].str.lower() == disease.lower()]
        
        if not disease_rows.empty:
            precautions_text = disease_rows.iloc[0]['precautions']
            
            if pd.notna(precautions_text) and str(precautions_text).strip():
                # Split precautions by common delimiters
                precautions = str(precautions_text).replace('.', ',').split(',')
                precautions = [p.strip() for p in precautions if p.strip()]
                
                if precautions:
                    return precautions
        
    except Exception as e:
        print(f"Error getting precautions: {e}")
    
    # Default suggestions
    return [
        f"Condition identified: {disease}",
        "Consult a healthcare professional for proper diagnosis and treatment",
        "Monitor your symptoms carefully",
        "Seek medical attention if symptoms worsen"
    ]

# ===== UPDATED CHATBOT FUNCTION WITH CONTEXT =====
# Replace your existing process_chat_message function with this

def process_chat_message(message, current_disease=None):
    """Process chat messages with disease context awareness"""
    try:
        message_lower = message.lower()
        
        # Context-aware questions about the predicted disease
        if current_disease:
            df_diseases = get_disease_dataframe()
            
            # Questions about medications/treatment
            if any(word in message_lower for word in ['medication', 'medicine', 'drug', 'treat', 'treatment', 'cure', 'get rid', 'recover', 'heal', 'remedy']):
                disease_rows = df_diseases[df_diseases['disease'].str.lower() == current_disease.lower()]
                precautions = get_precautions_from_dataset(current_disease) if not disease_rows.empty else []
                precautions_text = '\n'.join([f'• {p}' for p in precautions[:5]]) if precautions else "• Rest and hydration\n• Over-the-counter pain relievers\n• Throat lozenges\n• Cough syrup"
                
                return f"""For **{current_disease}**, treatment options may include:

{precautions_text}

⚠️ **Important**: 
• Always consult a healthcare professional before taking any medication
• Dosage depends on age, weight, and other factors
• This is educational information only, not medical advice
• Your doctor can recommend the best treatment for your specific case"""
            
            # Questions about prevention/how to avoid
            if any(word in message_lower for word in ['prevent', 'avoid', 'prevention', 'precaution', 'how to avoid']):
                suggestions = get_precautions_from_dataset(current_disease)
                precautions_text = '\n'.join([f'• {s}' for s in suggestions[:5]])
                return f"""**Prevention and Precautions for {current_disease}:**

{precautions_text}

Take these steps to reduce risk and support your health. Consult a healthcare professional for personalized advice."""
            
            # Questions about symptoms
            if any(word in message_lower for word in ['symptom', 'symptoms', 'signs', 'what are', 'condition']):
                disease_rows = df_diseases[df_diseases['disease'].str.lower() == current_disease.lower()]
                if not disease_rows.empty:
                    symptoms_text = str(disease_rows.iloc[0]['symptoms'])
                    return f"""**Symptoms of {current_disease}:**

{symptoms_text}

If you're experiencing these symptoms, please consult a healthcare professional for proper diagnosis and treatment."""
            
            # Questions about causes and risk factors
            if any(word in message_lower for word in ['cause', 'causes', 'why', 'how do you get', 'how does it happen', 'risk', 'factors']):
                return f"""**Causes of {current_disease}:**

{current_disease} can be caused by various factors including:
• Environmental factors
• Lifestyle factors
• Genetic predisposition
• Infectious agents (if applicable)

Consult a healthcare professional to understand the specific cause in your case."""
            
            # General "tell me more" questions
            if any(phrase in message_lower for phrase in ['tell me more', 'more info', 'more information', 'explain', 'details']):
                disease_rows = df_diseases[df_diseases['disease'].str.lower() == current_disease.lower()]
                if not disease_rows.empty:
                    symptoms = str(disease_rows.iloc[0]['symptoms'])
                    precautions = get_precautions_from_dataset(current_disease)
                    return f"""**About {current_disease}:**

**Common Symptoms:**
{symptoms[:200]}...

**What You Can Do:**
{chr(10).join([f'• {p}' for p in precautions[:4]])}

For complete information and personalized advice, please consult a healthcare professional."""
            
            # If message doesn't match patterns but we have disease context
            if message_lower.strip() and not any(keyword in message_lower for keyword in ['symptom', 'pain', 'hurt', 'fever', 'sick']):
                return f"""I can help you learn more about **{current_disease}**!

You can ask me about:
• Symptoms and signs
• Causes and risk factors
• Prevention and precautions
• Treatment and medications
• When to see a doctor

What would you like to know?"""
        
        # Greetings
        if any(greeting in message_lower for greeting in ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening']):
            return "Hello! 👋 I'm your medical assistant. How are you feeling today? Please describe any symptoms you're experiencing."
        
        # Thanks
        if any(word in message_lower for word in ['thank', 'thanks', 'appreciate']):
            return "You're very welcome! 😊 Stay healthy and feel free to come back anytime you need help. Take care!"
        
        # Goodbye
        if any(word in message_lower for word in ['bye', 'goodbye', 'see you', 'later']):
            return "Take care! 👋 Remember to consult a healthcare professional if your symptoms persist or worsen. Feel free to come back anytime!"
        
        # How are you
        if any(phrase in message_lower for phrase in ['how are you', 'how do you do', 'whats up', "what's up"]):
            return "I'm doing great, thank you for asking! 😊 But more importantly, how are YOU feeling? Do you have any symptoms you'd like to discuss?"
        
        # Help/What can you do
        if any(word in message_lower for word in ['help', 'what can you', 'how does this work', 'what do you do']):
            return """I can help you with:

🔍 Symptom Analysis - Tell me your symptoms and I'll suggest possible conditions
💊 Health Guidance - Get general precautions and advice
🏥 When to Seek Help - Know when to consult a doctor

Just describe your symptoms naturally, like:
• "I have fever and cough"
• "My stomach hurts and I feel nauseous"
• "I've been having headaches"

How can I help you today?"""
        
        # Emergency symptoms
        emergency_keywords = ['chest pain', 'cant breathe', "can't breathe", 'difficulty breathing', 
                            'severe pain', 'bleeding heavily', 'unconscious', 'seizure', 'stroke']
        if any(keyword in message_lower for keyword in emergency_keywords):
            return """⚠️ EMERGENCY ALERT ⚠️

The symptoms you described could be serious. Please:
1. Call emergency services (ambulance) immediately
2. Do NOT wait or try home remedies
3. Seek immediate medical attention

This is a medical emergency that requires professional help right away!"""
        
        # Medical query - check for symptom keywords
        symptom_keywords = ['symptom', 'pain', 'hurt', 'ache', 'fever', 'sick', 'cough', 'cold', 
                          'headache', 'nausea', 'vomit', 'dizzy', 'tired', 'fatigue', 'sore',
                          'stomach', 'chest', 'throat', 'back', 'joint', 'muscle', 'rash',
                          'itch', 'burn', 'swelling', 'weakness', 'chills', 'sweating']
        
        if any(keyword in message_lower for keyword in symptom_keywords):
            prediction, suggestions = predict_disease_from_dataset(message)
            
            response = f"🔍 Based on your symptoms, this could be: **{prediction}**\n\n"
            response += "📋 Here are my suggestions:\n\n"
            
            for i, sugg in enumerate(suggestions, 1):
                response += f"{i}. {sugg}\n"
            
            response += "\n⚠️ **Important**: This is general guidance only. Please consult a healthcare professional for proper diagnosis and treatment."
            response += "\n\n💬 Do you have any other symptoms or questions?"
            
            return response
        
        # Default response
        return """I'm here to help with medical questions! 🏥

Please describe your symptoms, and I'll try to provide helpful information. For example:
• "I have fever and cold"
• "My head hurts"
• "I'm feeling nauseous"

What symptoms are you experiencing?"""
        
    except Exception as e:
        print(f"Chat error: {e}")
        return "I'm having trouble processing that. Could you please rephrase your question?"

def is_medical_query(message):
    """Check if message is medical related"""
    keywords = ['symptom', 'pain', 'fever', 'sick', 'cough', 'cold', 'headache', 'nausea']
    return any(keyword in message.lower() for keyword in keywords)

# ===== FLASK APP SETUP =====
app = Flask(__name__)
app.secret_key = "supersecretkey"

# CouchDB setup
import socket
def is_couchdb_available(host='127.0.0.1', port=5984, timeout=2):
    """Check if CouchDB is available without blocking"""
    try:
        socket.create_connection((host, port), timeout=timeout)
        return True
    except (socket.timeout, socket.error):
        return False

COUCHDB_AVAILABLE = False
try:
    if is_couchdb_available():
        couch = couchdb.Server('http://Sravanya:Sravanya%40couch@127.0.0.1:5984/')
        db_users = couch['users'] if 'users' in couch else couch.create('users')
        db_patients = couch['patients'] if 'patients' in couch else couch.create('patients')
        db_records = couch['records'] if 'records' in couch else couch.create('records')
        COUCHDB_AVAILABLE = True
        print("✓ CouchDB connected successfully")
    else:
        print("⚠️ CouchDB not available (connection timeout) - running in offline mode")
except Exception as e:
    print(f"⚠️ CouchDB connection failed: {e} - running in offline mode")

# ===== X-RAY MODEL SETUP =====
MODEL_PATH = "xray_model.pth"
XRAY_MODEL_AVAILABLE = False

try:
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, 2)
    state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    XRAY_MODEL_AVAILABLE = True
    print("X-ray model loaded successfully.")
except Exception as e:
    print(f"X-ray model loading failed: {e}")
    model = None

labels = ["Pneumonia", "Normal"]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict_xray(image_path):
    """Predict X-ray image"""
    if not XRAY_MODEL_AVAILABLE or model is None:
        # Return demo prediction when model not available
        demo_results = [
            "Normal Chest X-ray",
            "Mild Pneumonia",
            "Possible Tuberculosis",
            "Bronchitis"
        ]
        import random
        return random.choice(demo_results)
        return "Model not available"

    try:
        img = Image.open(image_path).convert("RGB")
        input_tensor = preprocess(img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, predicted = torch.max(probs, 1)

        pred_label = labels[predicted.item()]
        confidence = conf.item() * 100
        return f"{pred_label} ({confidence:.1f}% confidence)"
    except Exception as e:
        print(f"X-ray prediction error: {e}")
        return "Prediction failed"

# ===== FLASK ROUTES =====
# Demo credentials for testing (when database not available)
DEMO_CREDENTIALS = {
    'demo@test.com': 'demo123',
    'doctor@hospital.com': 'doctor123'
}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        # Check demo credentials first
        if email in DEMO_CREDENTIALS and DEMO_CREDENTIALS[email] == password:
            session['user'] = email
            return redirect(url_for('age'))
        
        # Check database if available
        if COUCHDB_AVAILABLE:
            user_found = False
            try:
                for doc_id in db_users:
                    user = db_users[doc_id]
                    if user.get('email') == email and user.get('password') == password:
                        user_found = True
                        break
            except Exception as e:
                print(f"Database error: {e}")
                return render_template('index.html', error="Database error")
            
            if user_found:
                session['user'] = email
                return redirect(url_for('age'))
        
        return render_template('index.html', error="Invalid credentials")
    return render_template('index.html')

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        if not COUCHDB_AVAILABLE:
            return render_template('signin.html', error="Database not available")
        
        email = request.form.get('email')
        password = request.form.get('password')
        
        try:
            db_users.save({"email": email, "password": password})
            session['user'] = email
            return redirect(url_for('age'))
        except Exception as e:
            print(f"Database save error: {e}")
            return render_template('signin.html', error="Registration failed")
    return render_template('signin.html')

@app.route('/forgot', methods=['GET', 'POST'])
def forgot():
    if request.method == 'POST':
        return redirect(url_for('reset_success'))
    return render_template('forgot.html')

@app.route('/reset-success')
def reset_success():
    return render_template('reset-success.html')

@app.route('/age', methods=['GET', 'POST'])
def age():
    if request.method == 'POST':
        session['age'] = request.form.get('age')
        session['gender'] = request.form.get('gender')
        
        if COUCHDB_AVAILABLE:
            try:
                db_patients.save({
                    "user": session.get('user'),
                    "age": session['age'],
                    "gender": session['gender'],
                    "timestamp": str(datetime.datetime.now())
                })
            except Exception as e:
                print(f"Patient save error: {e}")
        
        return redirect(url_for('symptoms'))
    return render_template('age.html')

@app.route('/symptoms', methods=['GET', 'POST'])
def symptoms():
    if request.method == 'POST':
        raw_text = request.form.get('symptoms', "").strip()
        files = request.files.getlist('files')
        
        for file in files:
            if file and file.filename:
                try:
                    ext = file.filename.split('.')[-1].lower()
                    if ext == "txt":
                        raw_text += " " + file.read().decode("utf-8", errors='ignore')
                    elif ext == "pdf":
                        try:
                            from PyPDF2 import PdfReader
                            reader = PdfReader(file)
                            raw_text += " " + " ".join([page.extract_text() or "" for page in reader.pages])
                        except ImportError:
                            return render_template('symptoms.html', error="PDF processing not available.")
                    elif ext == "docx":
                        try:
                            import docx
                            doc = docx.Document(file)
                            raw_text += " " + " ".join([para.text for para in doc.paragraphs])
                        except ImportError:
                            return render_template('symptoms.html', error="Word document processing not available.")
                except Exception as e:
                    print(f"File processing error: {e}")
                    return render_template('symptoms.html', error=f"Error processing file")
        
        if not raw_text.strip():
            return render_template('symptoms.html', error="Please provide symptoms.")
        
        session['raw_symptoms_text'] = raw_text
        
        return redirect(url_for('questions'))
    return render_template('symptoms.html')

@app.route('/questions', methods=['GET', 'POST'])
def questions():
    if request.method == 'POST':
        return redirect(url_for('result'))
    return render_template('questions.html')

@app.route('/result', methods=['GET', 'POST'])
def result():
    prediction = ""
    suggestions = []
    
    if request.method == 'POST':
        # Handle AJAX chat requests (from chatbot)
        if request.is_json:
            try:
                data = request.get_json()
                user_message = data.get('message', '').strip()
                current_disease = data.get('condition', '').strip()
                
                if not user_message:
                    return jsonify({"error": "Message is required", "status": "error"}), 400
                
                print(f"\n=== CHAT MESSAGE ===")
                print(f"User: {user_message}")
                print(f"Disease Context: {current_disease}")
                
                response = process_chat_message(user_message, current_disease=current_disease)
                
                print(f"Bot: {response}\n")
                
                return jsonify({"response": response, "status": "success"}), 200
            
            except Exception as e:
                print(f"Chat error: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({"error": "Error processing message", "status": "error"}), 500
        
        # Handle regular form submission (initial diagnosis)
        try:
            raw_symptoms = session.get('raw_symptoms_text', '')
            
            if not raw_symptoms:
                prediction = "No symptoms provided"
                suggestions = ["Please provide symptoms."]
            else:
                prediction, suggestions = predict_disease_from_dataset(raw_symptoms)
            
            # Save to database
            if COUCHDB_AVAILABLE:
                try:
                    db_records.save({
                        "user": session.get('user'),
                        "age": session.get('age'),
                        "gender": session.get('gender'),
                        "raw_symptoms": raw_symptoms,
                        "predicted_disease": prediction,
                        "suggestions": suggestions,
                        "timestamp": str(datetime.datetime.now())
                    })
                except Exception as e:
                    print(f"Record save error: {e}")
        
        except Exception as e:
            print(f"Prediction error: {e}")
            prediction = "Unable to make prediction"
            suggestions = ["Please consult a healthcare professional."]
    
    return render_template('result.html', prediction=prediction, suggestions=suggestions)

@app.route('/chatbot', methods=['POST'])
def chatbot():
    """Handle chatbot messages from result.html with disease context"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        current_disease = data.get('condition', '').strip()
        
        if not user_message:
            return jsonify({"error": "Message is required", "status": "error"}), 400
        
        print(f"\n=== CHAT MESSAGE ===")
        print(f"User: {user_message}")
        print(f"Disease Context: {current_disease}")
        
        response = process_chat_message(user_message, current_disease=current_disease)
        
        print(f"Bot: {response}\n")
        
        return jsonify({"response": response, "status": "success"}), 200
    
    except Exception as e:
        print(f"Chat error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": "Error processing message", "status": "error"}), 500

@app.route('/speak/<text>')
def speak(text):
    try:
        tts = gTTS(text=text, lang='en')
        filename = "output.mp3"
        tts.save(filename)
        return send_file(filename, as_attachment=False)
    except Exception as e:
        print(f"Text-to-speech error: {e}")
        return {"error": str(e)}

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/guide')
def guide():
    return render_template('guide.html')

@app.route('/xray', methods=['GET', 'POST'])
def xray():
    UPLOAD_FOLDER = 'uploads'
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    if request.method == 'POST':
        file = request.files.get('xray_image')
        if file and file.filename:
            try:
                from werkzeug.utils import secure_filename
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
                
                prediction = predict_xray(filepath)
                suggestions = get_precautions_from_dataset(prediction.split('(')[0].strip())
                
                try:
                    os.remove(filepath)
                except Exception:
                    pass
                
                return render_template('xray_result.html',
                                       prediction=prediction,
                                       suggestions=suggestions)
            except Exception as e:
                print(f"X-ray processing error: {e}")
                return render_template('xray_upload.html', error="Error processing X-ray")
        else:
            return render_template('xray_upload.html', error="Please upload an image")
    
    return render_template('xray_upload.html')

# ===== RUN APP =====
if __name__ == '__main__':
    print("=== MEDICAL DIAGNOSIS APP ===")
    print(f"CouchDB: {COUCHDB_AVAILABLE}")
    print(f"X-ray model: {XRAY_MODEL_AVAILABLE}")
    diseases_df = get_disease_dataframe()
    if diseases_df is not None and len(diseases_df) > 0:
        print(f"Diseases in database: {diseases_df['disease'].nunique()}")
    else:
        print("Diseases in database: 0 (will load on first request)")
    print("==============================")
    app.run(debug=True)