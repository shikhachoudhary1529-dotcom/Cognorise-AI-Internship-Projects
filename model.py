import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# %% Inspect scores and retain only valid records
data = pd.read_csv('../students.zip').drop_duplicates().dropna()
scores = ['math score','reading score','writing score']
for col in scores:
    data = data[data[col].between(0,100)]
print(data[scores].describe().round(1))
train, test = train_test_split(data, test_size=.2, random_state=42)
fig, axes = plt.subplots(1,2,figsize=(10,4))
train.plot.scatter(x='reading score', y='math score', alpha=.35, ax=axes[0])
train.groupby('test preparation course')['math score'].mean().plot.bar(
    ax=axes[1], rot=0, color='#168579', ylabel='Mean math score', ylim=(0,100))
plt.tight_layout()
plt.show()
print(train[scores].corr().round(2))

# %% Estimate math scores assuming both language results are already available
def features(frame):
    reading, writing = frame['reading score'], frame['writing score']
    return pd.DataFrame({'language_mean':(reading+writing)/2,
                         'gap':abs(reading-writing),
                         'prepared':frame['test preparation course'].eq('completed').astype(int)})

y = test['math score']
results = test[scores].copy()
for model in [Ridge(), RandomForestRegressor(min_samples_leaf=10, random_state=42)]:
    model.fit(features(train), train['math score'])
    pred = model.predict(features(test)).clip(0,100)
    name = type(model).__name__
    results[name] = pred.round(1)
    print(f'{name}  MAE {mean_absolute_error(y,pred):.2f}  RMSE {root_mean_squared_error(y,pred):.2f}  R2 {r2_score(y,pred):.3f}')
    print('Below 60 missed:', ((pred>=60)&(y<60)).sum(), 'of', (y<60).sum())
results.to_csv('predictions.csv', index=False)
print(results.head())
