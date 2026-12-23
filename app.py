import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
import nlp

st.set_page_config(page_title="Newsdesk: news classifier", page_icon="📰", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;600&family=Source+Sans+3:wght@400;600&display=swap');
html, body, p, label, button, textarea {font-family:'Source Sans 3',sans-serif;}
h1,h2,h3 {font-family:'Source Serif 4',Georgia,serif !important; font-weight:600 !important;}
h1 {font-size:3.2rem !important; border-bottom:3px double #14233b; padding-bottom:.6rem;}
[data-testid="stMetricValue"] {font-family:'Source Serif 4',serif;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the model (first visit only)...")
def load():
    df = nlp.load_data()
    model, res, _ = nlp.train(df)
    return df, model, res

df, model, res = load()
st.title("Newsdesk")
st.write("Paste a news story and Newsdesk files it under business, entertainment, "
         "politics, sport or tech, then shows how it read the text.")
t1, t2, t3, t4 = st.tabs(["Classify", "Text analysis", "Performance", "About"])

EXAMPLES = {
    "Business": "Oil prices climbed on Tuesday as the central bank warned that inflation could hurt company profits.",
    "Sport": "The striker scored twice as United won the cup final at Wembley.",
    "Tech": "Google unveiled new software that lets mobile phone users search the internet by voice.",
    "Politics": "The prime minister faced questions in parliament over the government's election promises.",
    "Entertainment": "The film won best picture and its lead actress took home an award at the ceremony."}

with t1:
    pick = st.selectbox("Start from an example", list(EXAMPLES))
    text = st.text_area("News text", EXAMPLES[pick], height=180)
    if st.button("Classify story", type="primary"):
        cleaned = nlp.clean(text)
        if model[0].transform([cleaned]).nnz == 0:
            st.warning("No known words found. Enter a longer story in English.")
        else:
            probs = pd.Series(model.predict_proba([cleaned])[0], index=model.classes_).sort_values(ascending=False)
            st.subheader(f"{probs.index[0].title()}")
            st.caption(f"Confidence {probs.iloc[0]:.1%}")
            for cat, p in probs.items():
                st.progress(float(p), text=f"{cat.title()}  {p:.1%}")

with t2:
    st.caption("Uses the text in the Classify tab.")
    if text.strip():
        steps = nlp.preprocess_steps(text)
        st.subheader("Preprocessing")
        for name, out in steps.items():
            with st.expander(name):
                st.write(out if isinstance(out, str) else " | ".join(out))
        cleaned = " ".join(steps["Lemmatization"])
        if cleaned:
            st.subheader("Bag of Words and TF-IDF")
            cv = CountVectorizer()
            counts = cv.fit_transform([cleaned]).toarray()[0]
            bow = pd.DataFrame({"Term": cv.get_feature_names_out(), "BoW count": counts})
            tfidf = model[0].transform([cleaned]).toarray()[0]
            vocab = model[0].vocabulary_
            bow["TF-IDF weight"] = [tfidf[vocab[w]] if w in vocab else 0.0 for w in bow.Term]
            st.dataframe(bow.sort_values("TF-IDF weight", ascending=False), hide_index=True, width="stretch")
        pos, ner = nlp.analyse(text)
        st.subheader("Named entities")
        if ner.empty:
            st.write("No named entities found in this text.")
        else:
            st.dataframe(ner, hide_index=True, width="stretch")
        st.subheader("Part-of-speech tags")
        st.dataframe(pos, hide_index=True, width="stretch")

with t3:
    rep = res["report"]
    avg = rep["macro avg"]
    cols = st.columns(4)
    for col, (name, val) in zip(cols, [("Accuracy", res["accuracy"]), ("Precision", avg["precision"]),
                                       ("Recall", avg["recall"]), ("F1 score", avg["f1-score"])]):
        col.metric(name, f"{val:.2%}")
    st.caption(f"Macro averages on {res['n_test']} unseen articles; trained on {res['n_train']}.")
    per = pd.DataFrame({c: rep[c] for c in model.classes_}).T
    st.subheader("Results by category")
    st.dataframe(per.style.format({"precision": "{:.2%}", "recall": "{:.2%}", "f1-score": "{:.2%}", "support": "{:.0f}"}), width="stretch")
    st.subheader("Confusion matrix")
    st.caption("Rows are true categories, columns are predictions.")
    st.dataframe(res["matrix"], width="stretch")
    st.write("Precision: of the stories given a label, the share that was correct. "
             "Recall: of the stories that truly belong to a category, the share found. "
             "F1: the balance of the two.")

with t4:
    st.subheader("What this site does")
    st.write("Newsdesk sorts English news stories into five sections. It could help an editor "
             "or a news app organise incoming articles.")
    st.subheader("How it works")
    st.write("Text is lowercased, cleaned, tokenized, stripped of stop words and lemmatized. "
             "TF-IDF turns it into numbers and logistic regression picks the category. "
             "spaCy handles part-of-speech tags and named entities.")
    st.subheader("Data and limits")
    st.write(f"{len(df)} unique BBC News articles from 2004–2005. Newer topics may be "
             "misread, and every input is forced into one of the five categories.")
    st.bar_chart(df.category.value_counts())
