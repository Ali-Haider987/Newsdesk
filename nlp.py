"""Shared NLP pipeline used by run_tasks.py and app.py."""
import re, string
import nltk, spacy, pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

for pkg in ("punkt_tab", "stopwords", "wordnet"):
    nltk.download(pkg, quiet=True)
STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()

def preprocess_steps(text):
    """Return every preprocessing stage so each one can be shown."""
    lower = text.lower()
    regex = re.sub(r"https?://\S+|www\.\S+|\S+@\S+|\d+", " ", lower)
    nopunct = regex.translate(str.maketrans({c: " " for c in string.punctuation + "£’‘“”"}))
    tokens = word_tokenize(nopunct)
    nostop = [t for t in tokens if t not in STOP and len(t) > 1]
    lemmas = [LEMMA.lemmatize(t) for t in nostop]
    return {"Lowercasing": lower, "Regular expressions": regex,
            "Punctuation removal": nopunct, "Tokenization": tokens,
            "Stop-word removal": nostop, "Lemmatization": lemmas}

def clean(text):
    return " ".join(preprocess_steps(text)["Lemmatization"])

def load_data(path="bbc-news-data.csv"):
    df = pd.read_csv(path, sep="\t")
    df["text"] = df["title"] + ". " + df["content"]
    return df.drop_duplicates(subset="text").reset_index(drop=True)

def train(df):
    """Split first, then fit TF-IDF on training data only (no leakage)."""
    X = df["text"].apply(clean)
    Xtr, Xte, ytr, yte = train_test_split(
        X, df["category"], test_size=0.2, stratify=df["category"], random_state=42)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000))
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    results = {
        "accuracy": accuracy_score(yte, pred),
        "report": classification_report(yte, pred, output_dict=True),
        "matrix": pd.DataFrame(confusion_matrix(yte, pred, labels=model.classes_),
                               index=model.classes_, columns=model.classes_),
        "n_train": len(Xtr), "n_test": len(Xte)}
    return model, results, (Xtr, Xte, ytr, yte)

_spacy = None
def analyse(text):
    """POS tags and named entities. Uses the original, cased text."""
    global _spacy
    _spacy = _spacy or spacy.load("en_core_web_sm")
    doc = _spacy(text)
    pos = pd.DataFrame([(t.text, t.pos_, t.tag_, spacy.explain(t.tag_)) for t in doc if not t.is_space],
                       columns=["Token", "POS", "Tag", "Meaning"])
    ner = pd.DataFrame([(e.text, e.label_, spacy.explain(e.label_)) for e in doc.ents],
                       columns=["Entity", "Label", "Meaning"])
    return pos, ner
