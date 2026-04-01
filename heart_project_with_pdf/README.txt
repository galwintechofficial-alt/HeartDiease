
Upgraded Heart Disease Project with PDF Report & Matplotlib Plots

Files:
- app.py (Flask app; has /predict and /download_report)
- model_train.py (train RandomForest, saves model.pkl, scaler.pkl, and static/images/feature_importance.png)
- report_generator.py (creates PDF report using ReportLab + matplotlib images)
- templates/ (index.html, result.html)
- static/ (css, js, images)
- reports/ (generated reports)

How to run:
1) Put your data.csv (columns: age,gender,trestbps,chol,oldpeak,thal,target) into the folder.
2) Install requirements:
   pip install flask pandas scikit-learn matplotlib reportlab
3) Train model:
   python model_train.py data.csv
4) Start server:
   python app.py
5) Open http://127.0.0.1:5000

Notes:
- After predicting, click 'Download PDF Report' to generate and download a PDF that includes feature importance and input summary.
- You can adjust thresholds or change plots in report_generator.py
