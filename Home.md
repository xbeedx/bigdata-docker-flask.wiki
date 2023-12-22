# Techs used

## Generate a random english word 

Use of the [nltk](https://www.nltk.org/) library 
```py
from nltk.corpus import words
nltk.download('words')
random.choice(words.words())
```

## Mongo 

```py
mongo_client = MongoClient("mongodb://{{host: localhost if local, or container name if run in a docker }}}:{{port}}/")
```

```py
# Configuration de MongoDB
mongo_db = mongo_client[{{BD}}]  # Ceci est le nom de la base de données
mongo_collection = mongo_db[{{collection}}]  # Ceci est le nom de la collection
```

## Redis 
```py
redis_client = redis.Redis(host={{host: localhost if local, or container name if run in a docker }}, port={{port}}, db=0)
```

## Calculate cos similarity between 2 vectors
```py
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

## Open ai 

### Version used : 0.28

### Client
```py
messages = [
                    {"role": "system", "content": {{System prompt}}},
                    {"role": "user", "content": {{User Message}}},
                    {"role": "assistant", "content": {{Assistant Message}}},
                    ...
                ]

openai.api_key = os.getenv('OPENAI_API_KEY')
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            tools=tools,
        )
```

### pass functions to client 

```py
 tools = [
            {
                "type": "function",
                "function": {
                    "name": {{name}},
                    "description": {{description}},
                    "parameters": {
                        "type": {{type}},
                        "properties": {},
                        "required": [{{parameters}}]
                    },
                },
            },
]

tool_calls = response['choices'][0]['message'].get('tool_calls')
```

### Get text embedding
```py
def get_embedding(text):
    response = openai.Embedding.create(input=[text], engine="text-embedding-ada-002")
    return response["data"][0]["embedding"]
```

### Get key words from text 
```py
def extract_important_keywords(texts, top_n=10):
    # On détecte la langue et utilise les stopwords correspondants
    lang = detect(texts[0])
    try:
        lang_stopwords = set(stopwords.words(lang))
    except:
        lang_stopwords = set(stopwords.words('english'))  # Fallback sur l'anglais

    # On ajoute les signes de ponctuation aux stopwords
    lang_stopwords.update(string.punctuation)

    # On tokenize et filtre les stopwords
    words = [word for text in texts for word in word_tokenize(text) if word.lower() not in lang_stopwords]
    tagged_words = pos_tag(words)

    # On filtre les noms propres, les noms, les adjectifs et les verbes
    filtered_words = [word for word, tag in tagged_words if tag in ['NNP', 'NN', 'JJ', 'VB']]

    vect = TfidfVectorizer(stop_words=lang_stopwords)
    tfidf_matrix = vect.fit_transform([' '.join(filtered_words)])
    feature_array = np.array(vect.get_feature_names_out())
    tfidf_sorting = np.argsort(tfidf_matrix.toarray()).flatten()[::-1]

    top_keywords = feature_array[tfidf_sorting][:top_n]
    return top_keywords.tolist()
```

### Use openai to classify a text
```py
def get_openai_classification(text):
    openai.api_key = os.getenv('OPENAI_API_KEY')
    
    response = openai.Completion.create(
            engine="text-davinci-003",  
            prompt=f"Classify the following text into a single category (for example, if the text talk about programming the category will be Programming): '{text}'\nCategory:",
            max_tokens=10,  
            temperature=0 
        )

    category = response.choices[0].text.strip()
    return category.split('\n')[0].strip()
```

## Panda 

### Export mongo collection to .xlsx
```py
def generate_excel_file(collection_name):
    collection_cursor = mongo_db[collection_name].find()
    df = pd.DataFrame(list(collection_cursor))
    excel_path = os.path.join('static', 'files', f'{collection_name}.xlsx')
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)
    df.to_excel(excel_path, index=False)
    return excel_path
```

