# Newsdesk: multiclass news classification

Dataset: BBC News Archive (Kaggle) https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive
2,225 articles (2,127 after removing duplicates), 5 classes.

| File | Purpose |
|---|---|
| nlp.py | Preprocessing, training, POS, NER |
| run_tasks.py | Tasks 1-5, printed in order |
| app.py | Task 6: web app |
| bbc-news-data.csv | Data (tab separated) |
| requirements.txt | Libraries |
| .streamlit/config.toml | Colour theme |

## Run on your computer (Python 3.12)
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python run_tasks.py
    streamlit run app.py

## Put it live (free, Streamlit Community Cloud)
1. Sign in at github.com and create a new PUBLIC repository, e.g. newsdesk.
2. Click "Add file" > "Upload files", drag in all files from this folder, then Commit.
   app.py must be at the top level of the repository, not inside a subfolder.
3. If .streamlit was not uploaded (it is a hidden folder): "Add file" > "Create new file",
   name it .streamlit/config.toml, paste the contents, Commit.
4. Go to share.streamlit.io and sign in with GitHub.
5. Click "Create app" > deploy from GitHub. Choose your repository, branch main, file app.py.
6. Open "Advanced settings", choose Python 3.12, then click Deploy.
7. Wait several minutes. You get a public link ending in .streamlit.app. Submit that link.

## Troubleshooting
- "ModuleNotFoundError": check requirements.txt is at the top level.
- File not found for the CSV: keep its name exactly bbc-news-data.csv.
- App is asleep: open the link and click the wake-up button before your demo.

## Results (80/20 stratified split, 426 test articles)
Accuracy 99.30%, macro precision 99.19%, recall 99.36%, F1 99.27%.
Naive Bayes test macro F1 97.61%, Linear SVM 99.03%, Logistic Regression 99.27%.

## Interpretation (for task 5)
Errors are very few (3 of 426). Business and politics stories share words about the
economy and government, and tech overlaps with business. The score is high because
these five topics use distinct vocabulary and come from one publisher and period,
so expect lower accuracy on other or newer news.
