import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# ----------------------------
# Sample training data
# ----------------------------
data = {
    "resume": [
        "Python machine learning deep learning NLP TensorFlow data analysis",
        "HTML CSS JavaScript React frontend web development UI UX",
        "Java Spring Boot microservices backend API development",
        "SQL Excel data visualization Power BI analytics",
        "C++ embedded systems robotics microcontrollers hardware"
    ],
    "role": [
        "Data Scientist",
        "Web Developer",
        "Backend Developer",
        "Data Analyst",
        "Embedded Engineer"
    ]
}

df = pd.DataFrame(data)

# ----------------------------
# ML Pipeline (TF-IDF + Naive Bayes)
# ----------------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", MultinomialNB())
])

# Train model
model.fit(df["resume"], df["role"])

# ----------------------------
# Test with new resume
# ----------------------------
new_resume = input("Paste resume text: ")

prediction = model.predict([new_resume])

print("\nPredicted Job Role:", prediction[0])
