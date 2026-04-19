import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score

data = pd.read_csv("train.txt", sep = ";", header = None, names = ["text", "label"])
print(data.head())

X = data["text"]
Y = data["label"]

x_train, x_test, y_train, y_test = train_test_split(X,Y, random_state=42, test_size=0.2)

#converting text into vector numbers 
tfid = TfidfVectorizer(stop_words="english")
x_train_tfid = tfid.fit_transform(x_train)
x_test_tfid = tfid.transform(x_test)

#applying the machine learning model 
model = LogisticRegression(max_iter = 1000)
model.fit(x_train_tfid, y_train)

#making the prediction 
y_predict = model.predict(x_test_tfid)

#evaluating accuracy 
print(f"accurracy is: {accuracy_score(y_test, y_predict)}")
print(classification_report(y_test, y_predict))

def predict_sentiment(sentance):
    vector_sentance = tfid.transform([sentance])
    prediction = model.predict(vector_sentance)[0]
    print(f"the predicted emotion is {prediction}")

sentnace = input("Give me sentnace on your sentiments: ")
predict_sentiment(sentnace)