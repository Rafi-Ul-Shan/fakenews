import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC # SVC ki jagah LinearSVC bare data ke liye behtar hai
from sklearn.metrics import accuracy_score

texts = []
labels = []

# --- Step 1: Data Loading with Safety Checks ---
try:
    # CSV files load kar rahe hain
    fake_df = pd.read_csv('Fake.csv')
    true_df = pd.read_csv('True.csv')

    # Data ko manual lists mein convert kar rahe hain jaisa aapne manga
    # Fake news (Label 0)
    for text in fake_df['text']:
        if text.strip(): # Khali lines skip karne ke liye
            texts.append(text)
            labels.append(0)

    # True news (Label 1)
    for text in true_df['text']:
        if text.strip():
            texts.append(text)
            labels.append(1)

    if not texts:
        print("Error: Files khali hain ya data nahi mila!")
    else:
        # --- Step 2: Convert text → numbers (Vectorization) ---
        # stop_words aur max_features se performance behtar hogi
        vectorizer = CountVectorizer(stop_words='english', max_features=5000)
        X = vectorizer.fit_transform(texts)

        # --- Step 3: Train/test split ---
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.33, random_state=42)

        print(f"Total Data processed: {len(texts)} rows")
        print("-" * 30)

        # --- Step 4: Training and Results ---

        # Model 1: Naive Bayes
        nb = MultinomialNB()
        nb.fit(X_train, y_train)
        nb_pred = nb.predict(X_test)
        print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
        print("NB Predictions (first 10):", nb_pred[:10])

        # Model 2: Logistic Regression
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
        print("LR Predictions (first 10):", lr_pred[:10])

        # Model 3: SVM
        svm = LinearSVC(max_iter=2000)
        svm.fit(X_train, y_train)
        svm_pred = svm.predict(X_test)
        print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
        print("SVM Predictions (first 10):", svm_pred[:10])

        # --- Step 5: Custom Prediction ---
        print("-" * 30)
        sample_news = ["White House, Congress prepare for talks on spending, immigration"]
        sample_vec = vectorizer.transform(sample_news)

        print("Custom Sample Prediction:")
        print("NB:", "Real" if nb.predict(sample_vec)[0] == 1 else "Fake")
        print("LR:", "Real" if lr.predict(sample_vec)[0] == 1 else "Fake")
        print("SVM:", "Real" if svm.predict(sample_vec)[0] == 1 else "Fake")

except FileNotFoundError:
    print("Error: 'Fake.csv' ya 'True.csv' file nahi mili. Check karein ke files isi folder mein hain.")
except Exception as e:
    print(f"Koi aur masla pesh aya hai: {e}")