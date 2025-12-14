
"En este módulo se procesa,normaliza y tokeniza el texto"

import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer


#Utilizamos NLTK para el procesamientos del lenguaje natural.
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

def limpiar_texto(texto: str) -> str:
    
    #Se normaliza una cadena de texto, eliminando puntuación, convirtiendo a minúsculas y quitando stopwords (principalmente articulos).
    
    if not isinstance(texto, str):
        return ""

    texto = texto.lower()
    # Eliminamos puntuación
    texto = "".join([char for char in texto if char not in string.punctuation])
    
    # Tokenización de palabras
    tokens = word_tokenize(texto, language='spanish')
    
    stop_words = set(stopwords.words('spanish'))

    # Inicializamos el Stemmer para español
    stemmer = SnowballStemmer('spanish')
    
    # Aplicamos stemming a cada palabra que no sea stopword ya que mejora el entrenamiento del módelo
    tokens_limpios = [stemmer.stem(word) for word in tokens if word not in stop_words]
    
    return " ".join(tokens_limpios)
