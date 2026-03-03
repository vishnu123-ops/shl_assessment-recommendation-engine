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