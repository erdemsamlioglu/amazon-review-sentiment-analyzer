import joblib

def predict_sentiment(review: str, model, vectorizer):
    vec = vectorizer.transform([review])
    prob = model.predict_proba(vec)[0]
    label = model.predict(vec)[0]
    return label, prob.max()
