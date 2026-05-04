import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from flask import Flask, render_template, request, jsonify, session, redirect, flash
import tensorflow as tf
import numpy as np
import sqlite3
from tensorflow.keras.preprocessing import image
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "cotton_ai_secret"

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("cotton_disease_resnet101.h5", compile=False)

# ---------------- CLASSES ----------------
CLASSES = [
    "Bacterial Blight",
    "Curl Virus",
    "Healthy Leaf",
    "Leaf Hopper",
    "Leaf Redding",
    "Leaf Variation"
]

SOLUTIONS = {
    "Bacterial Blight": "Apply copper-based fungicides and use certified seeds.",
    "Curl Virus": "Control whiteflies and remove infected plants.",
    "Healthy Leaf": "Plant is healthy. No action required.",
    "Leaf Hopper": "Spray neem oil or recommended insecticides.",
    "Leaf Redding": "Apply balanced fertilizers and micronutrients.",
    "Leaf Variation": "Improve soil health and monitor crop regularly."
}

# ---------------- DATABASE ----------------
def get_db():
    return sqlite3.connect("database.db")

def init_db():
    db = get_db()
    cur = db.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT
        )
    """)
    db.commit()
    db.close()

init_db()

# ---------------- HELPERS ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        db = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM users WHERE username=?", (username,))
        user = cur.fetchone()
        db.close()

        if user and check_password_hash(user[1], password):
            session["user"] = username
            return redirect("/dashboard")
        else:
            flash("Invalid username or password")

    return render_template("index1.html")

# ---------------- REGISTER ----------------
@app.route("/register", methods=["POST"])
def register():
    username = request.form["username"]
    password = generate_password_hash(request.form["password"])

    db = get_db()
    cur = db.cursor()

    try:
        cur.execute("INSERT INTO users VALUES (?,?)", (username, password))
        db.commit()
        flash("Registered successfully! Please login.")
    except:
        flash("User already exists")
    finally:
        db.close()

    return redirect("/")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("dashboard.html")

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return jsonify({"error": "Unauthorized access"})

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]

    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"})

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # ---------------- PREDICTION ----------------
    img = image.load_img(filepath, target_size=(224, 224))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    index = np.argmax(prediction)

    disease = CLASSES[index]
    solution = SOLUTIONS[disease]

    return jsonify({
        "image_url": "/" + filepath,
        "disease": disease,
        "solution": solution
    })

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)