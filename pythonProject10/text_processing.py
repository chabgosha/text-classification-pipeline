import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Загрузка и очистка данных
def load_and_clean_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    # Удаление ненужных символов и приведение текста к нижнему регистру
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.lower()
    return text

# Токенизация текста
def tokenize(text):
    tokens = nltk.word_tokenize(text)
    return tokens

# Удаление стоп-слов
def remove_stopwords(tokens):
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens

# Лемматизация и стемминг
def lemmatize_and_stem(tokens):
    lemmatizer = WordNetLemmatizer()
    stemmer = PorterStemmer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    stemmed_tokens = [stemmer.stem(token) for token in lemmatized_tokens]
    return stemmed_tokens

# Основная функция обработки текста
def process_text(file_path):
    text = load_and_clean_data(file_path)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_and_stem(tokens)
    return ' '.join(tokens)
