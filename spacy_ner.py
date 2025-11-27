
import spacy

nlp = spacy.load('en_core_web_sm')

reviews = [
    "I absolutely love the Apple iPhone 12 — battery life is excellent and the camera is superb.",
    "Terrible experience with the Samsung headphones. The sound quality is poor and they broke after a week.",
    "The Acme Blender works fine for smoothies, but it's noisy.",
]

positive = {"good","great","excellent","love","amazing","perfect","superb","fine"}
negative = {"bad","terrible","poor","horrible","hate","disappointed","broke","broken"}

for text in reviews:
    doc = nlp(text)
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    tokens = {t.lemma_.lower() for t in doc if t.is_alpha}
    pos = len(tokens & positive)
    neg = len(tokens & negative)
    sent = "Positive" if pos > neg else "Negative" if neg > pos else "Neutral"
    print(text)
    print("Entities:", ents)
    print("Sentiment:", sent)
    print("-----")
