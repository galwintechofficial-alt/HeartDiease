
import os, matplotlib.pyplot as plt, numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import tempfile, datetime

FEATURE_NAMES = ["age","gender","trestbps","chol","oldpeak","thal"]

def _make_feature_importance_plot(model, out_path):
    # try to obtain feature importances or coefficients
    try:
        fi = None
        if hasattr(model, "feature_importances_"):
            fi = model.feature_importances_
        elif hasattr(model, "coef_"):
            fi = np.abs(model.coef_).ravel()
        if fi is None:
            fi = np.ones(len(FEATURE_NAMES))
    except Exception:
        fi = np.ones(len(FEATURE_NAMES))

    # normalize for display
    fi = np.array(fi)
    fi = fi / (fi.max() + 1e-9)
    y_pos = np.arange(len(FEATURE_NAMES))

    plt.figure(figsize=(6,3))
    plt.barh(y_pos, fi, align='center')
    plt.yticks(y_pos, FEATURE_NAMES)
    plt.xlabel('Relative importance')
    plt.title('Feature importance (approximate)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def _make_summary_plot(vals, out_path):
    # simple radar-like bar for the patient's feature magnitudes
    names = FEATURE_NAMES
    vals_arr = np.array(vals, dtype=float)
    plt.figure(figsize=(6,3))
    plt.bar(names, vals_arr)
    plt.title('Input feature values')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def generate_pdf_report(vals, model, scaler, out_dir='reports'):
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    pdf_path = os.path.join(out_dir, f'heart_report_{timestamp}.pdf')

    # prepare X for prob
    X = np.array([vals], dtype=float)
    if scaler is not None:
        Xs = scaler.transform(X)
    else:
        Xs = X

    try:
        prob = model.predict_proba(Xs)[0]
        prob_pos = prob[1] if len(prob) > 1 else prob[0]
    except Exception:
        pred = model.predict(Xs)[0]
        prob_pos = 0.9 if pred == 1 else 0.1

    # create temp images
    img1 = os.path.join(out_dir, f'fi_{timestamp}.png')
    img2 = os.path.join(out_dir, f'vals_{timestamp}.png')
    _make_feature_importance_plot(model, img1)
    _make_summary_plot(vals, img2)

    # create PDF
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    left = 40
    top = height - 40

    c.setFont("Helvetica-Bold", 18)
    c.drawString(left, top, "Heart Disease Risk Report")
    c.setFont("Helvetica", 10)
    c.drawString(left, top-20, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # patient inputs table
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, top-60, "Patient input values:")
    c.setFont("Helvetica", 10)
    y = top-80
    for name, v in zip(FEATURE_NAMES, vals):
        c.drawString(left, y, f"{name}: {v}")
        y -= 14

    # risk summary
    label = "Low / Medium / High based on model probability"
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y-10, f"Predicted probability of disease: {prob_pos:.3f}")
    # map label
    if prob_pos < 0.33:
        risk_label = "Low Risk"
    elif prob_pos < 0.66:
        risk_label = "Medium Risk"
    else:
        risk_label = "High Risk"
    c.drawString(left, y-30, f"Risk level: {risk_label}")

    # insert images
    try:
        c.drawImage(ImageReader(img1), left, y-320, width=500, height=150)
        c.drawImage(ImageReader(img2), left, y-500, width=500, height=150)
    except Exception as e:
        print("Could not add images to PDF:", e)

    c.showPage()
    c.save()

    return pdf_path
