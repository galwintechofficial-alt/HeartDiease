from flask import Flask, render_template, request, send_file, redirect, url_for, session, flash
import numpy as np
import pickle, os, json
from werkzeug.security import generate_password_hash, check_password_hash
from report_generator import generate_pdf_report

app = Flask(__name__)
app.secret_key = "supersecretkey"   # production-la change pannunga

# -------------------------------------------------
# Folders & user file
# -------------------------------------------------
os.makedirs("reports", exist_ok=True)
USERS_FILE = "users.json"

if not os.path.exists(USERS_FILE):
    json.dump({}, open(USERS_FILE, "w"))

# -------------------------------------------------
# Load MODEL (RandomForest – NO SCALER)
# -------------------------------------------------
MODEL_PATH = "model.pkl"
model = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        print("Model load error:", e)
        model = None

# -------------------------------------------------
# User helpers
# -------------------------------------------------
def load_users():
    try:
        return json.load(open(USERS_FILE, "r"))
    except Exception:
        return {}

def save_users(users):
    json.dump(users, open(USERS_FILE, "w"))

# -------------------------------------------------
# Session user for templates
# -------------------------------------------------
@app.context_processor
def inject_user():
    return dict(current_user=session.get("user"))

# -------------------------------------------------
# Login required decorator
# -------------------------------------------------
def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("user"):
            return fn(*args, **kwargs)
        flash("Please login first!", "warning")
        return redirect(url_for("login"))
    return wrapper

# -------------------------------------------------
# RISK LOGIC (CORRECT & USER-FRIENDLY)
# -------------------------------------------------
def risk_from_prob(prob):
    if prob < 0.35:
        return "Normal", "normal"
    elif prob < 0.65:
        return "Moderate Risk", "warning"
    else:
        return "High Risk", "abnormal"

# -------------------------------------------------
# Register
# -------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Enter username & password", "warning")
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

# -------------------------------------------------
# Login
# -------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user"):
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        users = load_users()
        if username in users and check_password_hash(users[username], password):
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("home"))

        flash("Invalid username or password", "danger")

    return render_template("login.html")

# -------------------------------------------------
# Logout
# -------------------------------------------------
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully", "info")
    return redirect(url_for("login"))

# -------------------------------------------------
# Home
# -------------------------------------------------
@app.route("/")
@login_required
def home():
    model_missing = model is None
    return render_template("index.html", model_missing=model_missing)

# -------------------------------------------------
# Predict
# -------------------------------------------------
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if model is None:
        flash("Model not found. Train the model first.", "danger")
        return redirect(url_for("home"))

    try:
        # ⚠️ FEATURE ORDER MUST MATCH TRAINING
        vals = [
            float(request.form.get("age", 0)),
            float(request.form.get("gender", 0)),   # 0 = Female, 1 = Male
            float(request.form.get("trestbps", 0)),
            float(request.form.get("chol", 0)),
            float(request.form.get("oldpeak", 0)),
            float(request.form.get("thal", 0))
        ]

        X = np.array([vals], dtype=float)

        prob = model.predict_proba(X)[0]
        prob_pos = float(prob[1])   # disease probability

        label, tag = risk_from_prob(prob_pos)

        latest = {
            "values": vals,
            "probability": prob_pos,
            "label": label,
            "user": session.get("user")
        }
        json.dump(latest, open("reports/last_prediction.json", "w"))

        return render_template(
            "result.html",
            label=label,
            prob=round(prob_pos, 3),
            tag=tag,
            vals=vals
        )

    except Exception as e:
        return f"Prediction error: {e}", 500

# -------------------------------------------------
# Download PDF
# -------------------------------------------------
@app.route("/download_report", methods=["POST"])
@login_required
def download_report():
    try:
        vals = [
            float(request.form.get("age", 0)),
            float(request.form.get("gender", 0)),
            float(request.form.get("trestbps", 0)),
            float(request.form.get("chol", 0)),
            float(request.form.get("oldpeak", 0)),
            float(request.form.get("thal", 0))
        ]

        pdf_path = generate_pdf_report(vals, model, None, out_dir="reports")
        return send_file(pdf_path, as_attachment=True)

    except Exception as e:
        return f"PDF generation failed: {e}", 500

# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
