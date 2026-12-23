"""Runs tasks 1-5 of the assignment in order.  Usage: python run_tasks.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
import pandas as pd
import nlp

SAMPLE = "Apple chief Tim Cook said in London on Monday that the company will invest $2bn in Britain."
df = nlp.load_data()
print("Dataset:", df.shape); print(df.category.value_counts())

print("\n=== 1. Text preprocessing ===")
for step, out in nlp.preprocess_steps(SAMPLE).items():
    print(f"{step}: {out}")

print("\n=== 2. Bag of Words and TF-IDF ===")
docs = df.text.head(5).apply(nlp.clean)
for name, vec in [("BoW", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
    m = vec.fit_transform(docs)
    table = pd.DataFrame(m.toarray(), columns=vec.get_feature_names_out())
    top = table.sum().nlargest(10).index
    print(f"\n{name}: shape {m.shape}\n{table[top].round(3)}")

print("\n=== 3. POS tagging and NER ===")
pos, ner = nlp.analyse(SAMPLE)
print(pos.to_string(index=False)); print(ner.to_string(index=False))

print("\n=== 4. Multiclass classification ===")
model, res, (Xtr, Xte, ytr, yte) = nlp.train(df)
for s in [SAMPLE, "The striker scored twice as United won the cup final."]:
    print(model.predict([nlp.clean(s)])[0], "<-", s)

print("\n=== 5. Evaluation ===")
print(classification_report(yte, model.predict(Xte), digits=4))
for name, clf in [("Naive Bayes", MultinomialNB()), ("Linear SVM", LinearSVC()),
                  ("Logistic Regression", model[-1])]:
    p = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), clf)
    cv = cross_val_score(p, Xtr, ytr, cv=5, scoring="f1_macro")
    p.fit(Xtr, ytr)
    print(f"{name}: CV macro F1 {cv.mean():.4f} | test macro F1 {f1_score(yte, p.predict(Xte), average='macro'):.4f}")
ConfusionMatrixDisplay.from_predictions(yte, model.predict(Xte), cmap="Blues", xticks_rotation=45)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")
