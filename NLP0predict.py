from pickle import load
import re


def clean_function(text):
    text = re.sub(r'<[^>]+>', ' ', text)             # Remove HTML tags
    text = re.sub(r'http\S+|www\S+|@\S+', ' ', text) # Remove URLs and emails
    text = re.sub(r'\d+', ' ', text)                 # Remove numbers
    text = re.sub(r'\s+', ' ', text).strip()         # Normalize spaces
    return text

f = open("LgModel.pkl","rb")
model = load(f)
f.close()

f = open("CV.pkl","rb")
cv = load(f)
f.close()

lang = input("Enter text : ")
clean_text = clean_function(lang)
vector_lang = cv.transform([clean_text])
result = model.predict(vector_lang)
print(result)

