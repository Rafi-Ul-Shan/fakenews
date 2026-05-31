import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC  # Large data ke liye LinearSVC fast hai
from sklearn.metrics import accuracy_score

# --- 1. Data Loading & Preparation ---
# Kaggle ki dono files load karein
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')

# Labels add karein (Fake = 0, True = 1)
fake_df['label'] = 0
true_df['label'] = 1

# Dono ko ek hi table mein jor dein (Combine)
df = pd.concat([fake_df, true_df]).reset_index(drop=True)

# Sirf 'text' aur 'label' column use karein
# (Aap 'title' bhi add kar sakte hain agar chahein)
X = df['text']
y = df['label']

# --- 2. Text to Numbers (Vectorization) ---
# Tip: stop_words='english' use karne se accuracy behtar hogi
vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X_vectorized = vectorizer.fit_transform(X)

# --- 3. Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.33, random_state=42)

print(f"Total Data: {len(df)} rows")
print("-" * 30)

# --- 4. Training and Results ---

# Model 1: Naive Bayes
nb = MultinomialNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, nb_pred) * 100:.2f}%")

# Model 2: Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_pred) * 100:.2f}%")

# Model 3: SVM (LinearSVC use kar rahe hain kyunke ye bare datasets par fast chalta hai)
svm = LinearSVC(max_iter=2000)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
print(f"SVM Accuracy: {accuracy_score(y_test, svm_pred) * 100:.2f}%")

# --- 5. Custom Prediction ---
print("-" * 30)
# sample_news = ["Breaking: Scientists discover a way to live forever using tea!"]
sample_news = ["White House, Congress prepare for talks on spending, immigration"]
# sample_news = ["I am UNINTIMIDATED by lib media attempts to smear and discredit me with their FAKE NEWS reports designed to silence me,  the former sheriff tweeted.  I will continue to poke them in the eye with a sharp stick and bitch slap these scum bags til they get it. I have been attacked by better people than them MAGA I am UNINTIMIDATED by lib media attempts to smear and discredit me with their FAKE NEWS reports designed to silence me. I will continue to poke them in the eye with a sharp stick and bitch slap these scum bags til they get it. I have been attacked by better people than them"]
sample_vec = vectorizer.transform(sample_news)

# print(f"Sample Prediction (NB): {'Real' if nb.predict(sample_vec)[0]==1 else 'Fake'}")
# print(f"Sample Prediction (LR): {'Real' if lr.predict(sample_vec)[0]==1 else 'Fake'}")
# print(f"Sample Prediction (SVM): {'Real' if svm.predict(sample_vec)[0]==1 else 'Fake'}")

print("NB:", nb.predict(sample_vec))
print("LR:", lr.predict(sample_vec))
print("SVM:", svm.predict(sample_vec))
