from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import pandas as pd

# ======================
# CONFIG APP
# ======================
app = Flask(__name__)
app.secret_key = "tp_secret"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# ======================
# LOAD MODEL (FROM COLAB)
# ======================
model = joblib.load("smartorient_model.pkl")
scaler = joblib.load("smartorient_scaler.pkl")

# ======================
# CONSTANTS (SAME AS COLAB)
# ======================
specialites_disponibles = [
    "civil", "informatique", "mecanique", "electrique"
]

dict_difficulte = {
    "MIT": 0.95,
    "Stanford": 0.93,
    "Harvard": 0.92,
    "Oxford": 0.88,
    "Cambridge": 0.87
}

# ======================
# DATABASE MODEL
# ======================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

# ======================
# ROUTES
# ======================
@app.route("/")
def guest():
    return render_template("guest.html")



@app.route("/apropos")
def apropos():
    return render_template("apropos.html")

# -------- LOGIN --------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(
            username=request.form["username"]
        ).first()

        if user and check_password_hash(user.password, request.form["password"]):
            session["user"] = user.username
            return redirect(url_for("dashboard"))

    return render_template("login.html")

# -------- REGISTER --------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        password_hash = generate_password_hash(request.form["password"])

        user = User(
            username=request.form["username"],
            email=request.form["email"],
            password=password_hash
        )
        db.session.add(user)
        db.session.commit()

        return redirect(url_for("login"))

    return render_template("register.html")

# -------- DASHBOARD --------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    username = session["user"]
    return render_template("dashboard.html", username=username)

# -------- RECOMMENDATION --------
@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    if "user" not in session:
        return redirect(url_for("login"))

    results = None

    if request.method == "POST":
        spec = request.form["spec"]
        cgpa = float(request.form["cgpa"])
        greQ = int(request.form["greQ"])
        toefl = int(request.form["toefl"])
        research = int(request.form["research"])
        industry = int(request.form["industry"])

        try:
            spec_encoded = specialites_disponibles.index(spec)
        except ValueError:
            spec_encoded = 0

        all_results = []

        for univ, diff in dict_difficulte.items():
            data = pd.DataFrame([{
                "cgpa_20": cgpa,
                "greQ": greQ,
                "greV": 155,
                "toeflScore": toefl,
                "total_exam_score": (greQ * 0.4) + (155 * 0.3) + (toefl * 0.3),
                "researchExp": research,
                "industryExp": industry,
                "univ_difficulty": diff,
                "spec_encoded": spec_encoded
            }])

            data = data[scaler.feature_names_in_]
            data_scaled = scaler.transform(data)

            prob = model.predict_proba(data_scaled)[0][1]

            all_results.append({
                "univ": univ,
                "score": round(prob * 100, 2)
            })

        results = sorted(all_results, key=lambda x: x["score"], reverse=True)[:3]

    return render_template("recommend.html", results=results)

# -------- LOGOUT --------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
