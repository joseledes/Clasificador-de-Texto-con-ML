
# En este módulo entrenamos al módelo para clasificar los textos ya tokenizados.

import random
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import text_preprocessor

# Generamos un dataset con Gemini de 1000 frases con su clasificación para entrenar al módelo son 50% positivas y 50% negativas.

def obtener_dataset_masivo():
    
    base_positivas = [
        "El producto es excelente, funciona de maravilla", "Me encanta, lo recomiendo totalmente",
        "Es bueno, cumple con lo que promete", "Estoy muy feliz con la compra",
        "La atención fue rápida y amable", "Llegó antes de lo esperado, genial",
        "Calidad precio insuperable", "Es justo lo que necesitaba",
        "El material se siente muy resistente", "Una de las mejores compras que hice",
        "Funciona perfecto, ninguna queja", "Muy útil y práctico para el día a día",
        "El diseño es hermoso y moderno", "Superó mis expectativas completamente",
        "La caja llegó en perfecto estado", "Instrucciones claras y fáciles de seguir",
        "El soporte técnico me ayudó al instante", "Es un producto de primera calidad",
        "Vale cada centavo que pagué", "Lo volvería a comprar sin dudarlo",
        "Excelente servicio postventa", "Muy satisfecho con el rendimiento",
        "Es tal cual se ve en la foto", "Me sorprendió la rapidez del envío",
        "Muy buen embalaje, todo protegido", "Funciona muy fluido y rápido",
        "La batería dura un montón", "Es muy cómodo de usar",
        "Gran variedad de funciones", "Todo correcto, vendedor recomendado",
        "La interfaz es muy intuitiva", "Se nota que es de buena marca",
        "Me solucionó un problema grande", "Es liviano y fácil de transportar",
        "El color es vibrante y bonito", "Tiene garantía extendida, eso me gusta",
        "Lo uso todos los días y sigue igual", "Me regalaron un cupón para la próxima",
        "La relación con el cliente es top", "Eficaz y eficiente, muy bien",
        "Me llegó un regalo sorpresa con el pedido", "Es compatible con todos mis dispositivos",
        "No hace nada de ruido, es silencioso", "Muy fácil de limpiar y mantener",
        "Lo compré para regalo y quedaron encantados", "La talla fue exacta, me queda bien",
        "El sabor es delicioso", "Las terminaciones son muy prolijas",
        "Buenísima experiencia de compra", "Cinco estrellas, impecable todo",
    ]

    base_negativas = [
        "Muy mala calidad, se rompió al uso", "Pésimo servicio, no llegó a tiempo",
        "Horrible, una pérdida de dinero total", "No sirve para nada, decepcionante",
        "Llegó roto y la caja en mal estado", "El vendedor nunca respondió mis mensajes",
        "Es muy caro para lo que ofrece", "No cumple con la descripción",
        "Dejó de funcionar a la semana", "El material parece de juguete barato",
        "Tardó un mes en llegar, inaceptable", "Me enviaron el color equivocado",
        "Instrucciones en chino, no entiendo nada", "Hace un ruido insoportable",
        "La batería no dura ni una hora", "Es muy complicado de usar",
        "El diseño es feo y anticuado", "Me siento estafado con esta compra",
        "La peor inversión que hice", "No lo recomiendo para nada",
        "El soporte técnico es un desastre", "Llegó incompleto, faltan piezas",
        "La caja estaba abierta y usada", "Es demasiado frágil, se raya fácil",
        "No es compatible con mi sistema", "El tamaño es mucho más chico de lo dicho",
        "Huele a plástico quemado", "Se calienta demasiado al usarlo",
        "La pantalla se ve borrosa", "Los botones se traban todo el tiempo",
        "No tiene las funciones que prometían", "Me cobraron de más en la tarjeta",
        "El reembolso es un trámite eterno", "Es muy pesado e incómodo",
        "La tela se rompió al primer lavado", "No tiene potencia, es muy débil",
        "El cable es cortísimo, no llega a nada", "Vino sucio y con marcas de dedos",
        "La aplicación se cuelga siempre", "No responden los mails de reclamo",
        "Es una imitación barata, no es original", "Me dio alergia el material",
        "El manual es confuso y tiene errores", "No tiene garantía real",
        "Lo devolví y no me dieron la plata", "Pésima experiencia, nunca más",
        "Es un engaño, la foto es falsa", "Se desarma solo al tocarlo",
        "Muy mala atención telefónica", "Cero estrellas, lamentable producto"
    ]
    
    
    reviews_pos = base_positivas * 10
    reviews_neg = base_negativas * 10
    
    labels_pos = ["Positivo"] * len(reviews_pos)
    labels_neg = ["Negativo"] * len(reviews_neg)
    
    # Unificar datos multiplicados
    reviews = reviews_pos + reviews_neg
    labels = labels_pos + labels_neg
    
    # Se unifica en un DF (DataFrame)
    df = pd.DataFrame({'review': reviews, 'sentimiento': labels})
    
    # Se mesclan las reviews aleatoriamente (Shuffle) para que no estén ordenados
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def crear_y_entrenar_modelo():
    print(">>> Generando dataset")
    
    df = obtener_dataset_masivo()
    
    # Mostrar conteo real para verificar
    print(f">>> Distribución de clases:\n{df['sentimiento'].value_counts()}")
    
    # Preprocesamiento
    df['clean_review'] = df['review'].apply(text_preprocessor.limpiar_texto)
    
    X = df['clean_review']
    y = df['sentimiento']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    
    # Configuración de módelo e hiperparametros
    modelo = make_pipeline(
        CountVectorizer(ngram_range=(1, 2)), 
        LogisticRegression(C=1.0)
    )
    
    modelo.fit(X_train, y_train)
    
    score = modelo.score(X_test, y_test)
    print(f"\n>>> Precisión del modelo en test: {score:.2%}")
    
    # Reporte detallado
    print("\n--- Reporte de Métricas Detallado ---")
    y_pred = modelo.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    return modelo
