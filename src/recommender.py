import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    def __init__(self, data_path):
        print("Reading CSV from:", data_path)  # debug
        self.df = pd.read_csv(data_path, encoding="utf-8")
        # Combine columns for better similarity
        self.df["combined"] = (
            self.df["skills"] + " " +
            self.df["job_role"] + " " +
            self.df["level"]
        )

        self.vectorizer = TfidfVectorizer()
        self.vectors = self.vectorizer.fit_transform(self.df["combined"])

    def recommend(self, user_input, job_role=None, level=None, top_n=3):
        user_vec = self.vectorizer.transform([user_input])
        similarity = cosine_similarity(user_vec, self.vectors).flatten()

        # Normalize scores
        similarity = (similarity - similarity.min()) / (similarity.max() - similarity.min() + 1e-6)

        self.df["score"] = similarity
        filtered_df = self.df.copy()

        if job_role:
            filtered_df = filtered_df[
                filtered_df["job_role"].str.contains(job_role, case=False)
            ]

        if level:
            filtered_df = filtered_df[
                filtered_df["level"].str.contains(level, case=False)
            ]

        results = filtered_df.sort_values(by="score", ascending=False).head(top_n)

        return results[["assessment_name", "job_role", "level", "score"]].to_dict(orient="records")