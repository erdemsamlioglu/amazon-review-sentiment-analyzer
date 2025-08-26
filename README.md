# Amazon Reviews Sentiment Analyzer

End-to-end NLP pipeline that predicts whether an Amazon product review is **positive** or **negative** and shows a confidence score. The app runs in a clean Streamlit UI.

## Demo

<p align="center">
  <img src="gifs/sentiment.gif" alt="Typing a review and getting a sentiment prediction in the Streamlit app" width="800" />
</p>

## What This Project Includes

- Data exploration in Jupyter
- Preprocessing & labeling sentiment
- TF-IDF vectorization
- Logistic Regression classifier
- **Downsampling** to balance class skew
- Evaluation with precision / recall / F1
- Streamlit app to test custom reviews

## NLP

- **Text preprocessing:** remove NaNs, clean review text
- **TF-IDF:** convert text → numerical features
- **Classification:** LogisticRegression to predict sentiment

## Model Performance & Adjustments

- The original dataset had ~95% positive reviews → biased model
- **Downsampling** balanced positives/negatives during training
- Final model: LogisticRegression on TF-IDF (max_features=5000)

**Example**

- Review: “The product arrived damaged and support was unhelpful. Really bad.”
- Prediction: **Negative**
- Confidence: **0.65**
  _(Before downsampling this was predicted Positive with low confidence.)_

## Real-Life Use Cases

- Aggregate and score large volumes of reviews
- Flag problematic reviews for moderation
- Power recommendation engines
- Visualize customer satisfaction trends

## How to Run

```bash
# 1) Install deps
pip install -r requirements.txt

# 2) (Optional) Train / re-train
python src/train_model.py

# 3) Run the app
streamlit run app.py
# or
python -m streamlit run app.py
# -> http://localhost:8501
```
