import re, json
from pathlib import Path
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# %% Group OCR boxes into rows and find possible line items
money = r'(?<![\d.])\d+(?:,\d{3})*\.\d{2}(?!\d)'
date_pattern = r'\b\d{1,2}[-/. ](?:\d{1,2}|[A-Z]{3})[-/. ](?:\d{4}|\d{2})\b'

def rows(path):
    boxes = []
    for line in path.read_text(encoding='utf-8-sig',errors='replace').splitlines():
        parts = line.split(',',8)
        if len(parts)!=9 or not parts[0].strip().isdigit():
            continue
        coords = list(map(float,parts[:8]))
        ys = coords[1::2]
        boxes.append((sum(ys)/4,min(coords[::2]),max(ys)-min(ys),parts[-1].strip().upper()))
    groups = []
    for box in sorted(boxes):
        if not groups or box[0]-groups[-1][0][0] > max(4,box[2]*.55):
            groups.append([])
        groups[-1].append(box)
    return [(' '.join(b[3] for b in sorted(group,key=lambda b:b[1])),max(b[2] for b in group)) for group in groups]

docs = {p.stem:rows(p) for p in sorted(Path('../receipts').glob('*.csv'))}
assert len(docs)==120 and all(docs.values())
truth = {k:json.loads(Path('../receipts',k+'.json').read_text(encoding='utf-8-sig')) for k in docs}
items = []
for key, lines in docs.items():
    for line,h in lines:
        amounts = re.findall(money,line)
        if amounts and re.search('[A-Z]{3}',line) and not re.search('TOTAL|CASH|TAX|CHANGE|ROUND|VISA',line):
            items.append((key,line,amounts[-1]))
pd.DataFrame(items,columns=['document','possible_item','last_amount']).to_csv('items.csv',index=False)
print('Candidate item rows',len(items))
print('Rows per receipt',pd.Series([len(v) for v in docs.values()]).describe())

# %% Rank candidates using layout and nearby words
def normalize(field,value):
    value = str(value).upper().strip()
    if field=='date':
        for fmt in ['%d/%m/%Y','%d/%m/%y','%d/%b/%Y','%d/%b/%y']:
            try:
                return datetime.strptime(re.sub('[-. ]','/',value),fmt).date().isoformat()
            except ValueError:
                pass
        return ''
    if field=='total':
        return value.replace(',','').replace('RM','').replace('$','').strip()
    return re.sub('[^A-Z0-9]','',value)

def candidates(lines,field):
    for i,(line,h) in enumerate(lines):
        if field=='company':
            values = [line] if i<8 and re.search('[A-Z]{3}',line) else []
        else:
            values = re.findall(money if field=='total' else date_pattern,line)
        for j,value in enumerate(values):
            if not normalize(field,value):
                continue
            features = [i,i/len(lines),h/max(1,max(t[1] for t in lines)),len(line),j,
                        sum(c.isdigit() for c in line)]
            for word in ['TOTAL','SUB','ROUND','TAX','CASH','CHANGE','DATE','SDN','BHD','JALAN','TEL','GST','INVOICE','RECEIPT','AMOUNT','DUE']:
                features.append(int(word in line))
            yield value, features

train,test = train_test_split(list(docs),test_size=.25,random_state=42)
models = {}
for field in ['company','date','total']:
    X,y = [],[]
    for k in train:
        for value,features in candidates(docs[k],field):
            X.append(features)
            y.append(normalize(field,value)==normalize(field,truth[k][field]))
    models[field] = RandomForestClassifier(n_estimators=150,min_samples_leaf=2,random_state=42).fit(X,y)

# %% Validate fields and compare with unseen answer keys
def extract(lines,field):
    options = list(candidates(lines,field))
    if not options:
        return '',0,True
    values,X = zip(*options)
    scores = models[field].predict_proba(X)[:,1]
    best = scores.argmax()
    value = values[best]
    valid = field!='total' or float(normalize(field,value))>0
    return value,round(scores[best],3),bool(scores[best]<.75 or not valid)

records = []
for k in test:
    for field in models:
        value,score,review = extract(docs[k],field)
        expected = truth[k][field]
        correct = bool(value) and normalize(field,value)==normalize(field,expected)
        records.append([k,field,value,expected,score,review,correct])
report = pd.DataFrame(records,columns=['id','field','prediction','expected','score','review','correct'])
report.to_csv('audit.csv',index=False)
summary = report.groupby('field')[['correct','review']].mean()
print(summary)
print(report[~report.correct].head(6).to_string(index=False))
summary.plot.bar(rot=0,ylim=(0,1.05),ylabel='Fraction of 30 receipts',color=['#168579','#cd7234'])
plt.tight_layout()
plt.show()
