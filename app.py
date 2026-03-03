from flask import Flask, request, jsonify, render_template
from src.recommender import Recommender
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "assessments.csv")

print("CSV PATH:", data_path)  # temporary debug

model = Recommender(data_path)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()

    skills = data.get("skills", "")
    job_role = data.get("job_role", None)
    level = data.get("level", None)
    top_n = int(data.get("top_n", 3))

    if not skills:
        return jsonify({"error": "Skills required"}), 400

    results = model.recommend(skills, job_role, level, top_n)

    return jsonify({
        "recommendations": results
    })


if __name__ == "__main__":
    app.run(debug=True)