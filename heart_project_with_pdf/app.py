from flask import Flask, render_template, request, send_file, redirect, url_for, session, flash
import numpy as np
import pickle, os, json
from werkzeug.security import generate_password_hash, check_password_hash
from report_generator import generate_pdf_report

app = Flask(__name__)
app.secret_key = "supersecretkey"   # change this in production

# -----------------------------
# Ensure necessary folders / files exist
# -----------------------------
os.makedirs("reports", exist_ok=True)
USERS_FILE = "users.json"
if not os.path.exists(USERS_FILE):
    json.dump({}, open(USERS_FILE, "w"))

# -----------------------------
# MODEL LOADING (robust)
# -----------------------------
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
model = None
scaler = None

if os.path.exists(MODEL_PATH):
    try:
        model = pickle.load(open(MODEL_PATH, "rb"))
    except Exception as e:
        print("Warning: could not load model.pkl:", e)
        model = None

if os.path.exists(SCALER_PATH):
    try:
        scaler = pickle.load(open(SCALER_PATH, "rb"))
    except Exception as e:
        print("Warning: could not load scaler.pkl:", e)
        scaler = None

# -----------------------------
# Helper: user store functions
# -----------------------------
def load_users():
    try:
        return json.load(open(USERS_FILE, "r"))
    except Exception:
        return {}

def save_users(users):
    json.dump(users, open(USERS_FILE, "w"))

# -----------------------------
# Make session username available in templates
# -----------------------------
@app.context_processor
def inject_user():
    return dict(current_user=session.get("user"))

# -----------------------------
# LOGIN REQUIRED DECORATOR
# -----------------------------
def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("user"):
            return fn(*args, **kwargs)
        else:
            flash("Please login first!", "warning")
            return redirect(url_for("login"))
    return wrapper

# -----------------------------
# RISK FUNCTION (UPDATED THRESHOLDS)
# -----------------------------
def risk_from_prob(prob_pos):
    if prob_pos < 0.5:
        return "Normal", "normal"
    else:
        return "Abnormal", "abnormal"


# -----------------------------
# REGISTER PAGE
# -----------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get("username","").strip()
        password = request.form.get("password","")

        if not username or not password:
            flash("Please enter username and password.", "warning")
            return redirect(url_for("register"))

        users = load_users()

        if username in users:
            flash("User already exists!", "danger")
            return redirect(url_for("register"))

        users[username] = generate_password_hash(password)
        save_users(users)

        flash("Registration successful! Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")

# -----------------------------
# LOGIN PAGE
# -----------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    # If already logged in, go to home
    if session.get("user"):
        return redirect(url_for("home"))

    if request.method == 'POST':
        username = request.form.get("username","").strip()
        password = request.form.get("password","")

        users = load_users()

        if username in users and check_password_hash(users[username], password):
            session["user"] = username
            flash("Login Successful!", "success")
            return redirect(url_for("home"))
        else:
            flash("Invalid username or password!", "danger")

    return render_template("login.html")

# -----------------------------
# LOGOUT
# -----------------------------
@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully!", "info")
    return redirect(url_for("login"))

# -----------------------------
# HOME (PREDICTION FORM) -> LOGIN REQUIRED
# -----------------------------
@app.route('/')
@login_required
def home():
    # If model not present, show a helpful message in the UI
    model_missing = model is None
    return render_template('index.html', model_missing=model_missing)

# -----------------------------
# PREDICT
# -----------------------------
@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if model is None:
        flash("Model not found. Please run model_train.py to create model.pkl and scaler.pkl.", "danger")
        return redirect(url_for("home"))

    try:
        # gather inputs - default to 0 if missing (should be validated in front-end)
        vals = [
            float(request.form.get('age', 0)),
            float(request.form.get('gender', 0)),
            float(request.form.get('trestbps', 0)),
            float(request.form.get('chol', 0)),
            float(request.form.get('oldpeak', 0)),
            float(request.form.get('thal', 0))
        ]
        X = np.array([vals], dtype=float)

        # apply scaler if available
        if scaler is not None:
            try:
                X = scaler.transform(X)
            except Exception as e:
                print("Warning: scaler transform failed:", e)

        # get probability for positive class, robustly
        prob_pos = None
        try:
            prob = model.predict_proba(X)[0]
            # if binary, positive class often index 1
            if len(prob) >= 2:
                prob_pos = float(prob[1])
            else:
                prob_pos = float(prob[0])
        except Exception:
            # fallback: use predict
            try:
                pred = model.predict(X)[0]
                prob_pos = 0.9 if pred == 1 else 0.1
            except Exception as e:
                return f"Model prediction failed: {e}", 500

        label, tag = risk_from_prob(prob_pos)

        latest = {"vals": vals, "prob": float(prob_pos), "label": label, "user": session.get("user")}
        # save a small JSON for potential later use (reports, history)
        try:
            json.dump(latest, open("reports/last_prediction.json", "w"))
        except Exception as e:
            print("Warning: could not write last_prediction.json:", e)

        return render_template("result.html",
                               label=label,
                               prob=round(float(prob_pos), 3),
                               tag=tag,
                               vals=vals)

    except Exception as e:
        return f"Error: {str(e)}", 500

# -----------------------------
# DOWNLOAD PDF REPORT
# -----------------------------
@app.route('/download_report', methods=['POST'])
@login_required
def download_report():
    if model is None:
        flash("Model not found. Please run model_train.py to create model.pkl and scaler.pkl.", "danger")
        return redirect(url_for("home"))

    vals = [
        float(request.form.get('age', 0)),
        float(request.form.get('gender', 0)),
        float(request.form.get('trestbps', 0)),
        float(request.form.get('chol', 0)),
        float(request.form.get('oldpeak', 0)),
        float(request.form.get('thal', 0))
    ]

    try:
        pdf_path = generate_pdf_report(vals, model, scaler, out_dir="reports")
    except Exception as e:
        return f"PDF generation failed: {e}", 500

    return send_file(pdf_path, as_attachment=True)

# -----------------------------
# RUN APP
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)
