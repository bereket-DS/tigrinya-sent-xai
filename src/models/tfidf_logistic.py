from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def create_model():
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=False,
                ngram_range=(1, 2),
                min_df=2,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
            ),
        ),
    ])

    return model