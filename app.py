from flask import Flask, request, jsonify, render_template
from src.recommender import Recommender
from flask import request, jsonify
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
import os
import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class RAGEngine:
    def __init__(self, data_path):
        self.df = pd.read_csv(data_path)
        self.embeddings = self.generate_embeddings(self.df["skills"].tolist())

    def generate_embeddings(self, texts):
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return np.array([e.embedding for e in response.data])

    def retrieve(self, query, top_k=3):
        query_embedding = client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding

        similarities = cosine_similarity(
            [query_embedding],
            self.embeddings
        )[0]

        top_indices = similarities.argsort()[-top_k:][::-1]
        return self.df.iloc[top_indices]

    def generate_response(self, query):
        retrieved = self.retrieve(query)
        context = "\n".join(
            retrieved["assessment_name"] + " - " + retrieved["skills"]
        )

        prompt = f"""
        User Query: {query}

        Based on the following SHL assessments:
        {context}

        Recommend the most relevant assessments.
        Provide structured output with:
        - Assessment Name
        - Job Role
        - Level
        """

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        return completion.choices[0].message.content


if __name__ == "__main__":
    app.run(host="0.0.0.0",port=10000)