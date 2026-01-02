# Career Guidance Chatbot using NLP

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

knowledge = [
    "EEE students can choose internships in power systems, EV, embedded systems and automation",
    "To prepare for internships, build projects, prepare resume and apply through LinkedIn",
    "Machine learning requires Python, statistics and basic mathematics",
    "For placements, focus on aptitude, programming and core subjects",
    "Higher studies require good CGPA, GRE and IELTS preparation"
]

answers = [
    "EEE students can apply for internships in power systems, EV, embedded systems and automation.",
    "You should build projects, prepare a good resume and apply through LinkedIn and college TPO.",
    "Machine learning needs Python, statistics, linear algebra and practice.",
    "For placements, focus on aptitude, coding skills and core subjects.",
    "Higher studies require good CGPA, GRE and IELTS preparation."
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(knowledge)

def chatbot(question):
    q_vec = vectorizer.transform([question])
    similarity = cosine_similarity(q_vec, X)
    index = similarity.argmax()
    return answers[index]

print("Chatbot Ready! Ask a question:")
question = input()
print("Bot:", chatbot(question))
