import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# %% Normalize before splitting so duplicate reviews cannot cross partitions
data = pd.read_csv('../imdb.zip').dropna()
data['review'] = (data.review.str.lower().str.replace('<[^>]+>', ' ', regex=True)
                  .str.replace("[^a-z']+", ' ', regex=True).str.strip())
data = data[data.review.ne('')].drop_duplicates('review')
print(data.sentiment.value_counts())
train, test = train_test_split(data, test_size=.2, random_state=42, stratify=data.sentiment)
fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax, (label, group) in zip(axes, train.groupby('sentiment')):
    counts = CountVectorizer(stop_words='english',max_features=10)
    freq = counts.fit_transform(group.review).sum(axis=0).A1
    pd.Series(freq,index=counts.get_feature_names_out()).sort_values().plot.barh(
        ax=ax,title=label.title()+' reviews', color='#168579')
plt.tight_layout()
plt.show()

# %% Compare classifiers on identical held-out reviews
tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_features=60000, sublinear_tf=True)
X = tfidf.fit_transform(train.review)
T = tfidf.transform(test.review)
fig, axes = plt.subplots(1,2,figsize=(9,4))
for ax, model in zip(axes,[MultinomialNB(),LogisticRegression(C=4,max_iter=400)]):
    model.fit(X,train.sentiment)
    pred = model.predict(T)
    name = type(model).__name__
    print(name, classification_report(test.sentiment,pred,digits=3))
    ConfusionMatrixDisplay.from_predictions(test.sentiment,pred,ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
plt.tight_layout()
plt.show()
errors = test.assign(prediction=pred,confidence=model.predict_proba(T).max(axis=1))
errors = errors[errors.sentiment!=pred].sort_values('confidence',ascending=False)
errors.head(20).to_csv('errors.csv',index=False)
for row in errors.head(3).itertuples():
    print(row.sentiment,'classified as',row.prediction, row.review[:250])
