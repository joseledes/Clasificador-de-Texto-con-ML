
# En este módulo se podrán ingresar las reseñas individualmente o en un archivo csv para que el programa lo clasifique y devuelva otro cvs con los resultados

import sys
import model_trainer       
import text_preprocessor   

def mostrar_bienvenida():
    print("\n" + "#"*50)
    print("   SISTEMA DE ANÁLISIS DE SENTIMIENTOS")
    print("#"*50)
    print("Cargando cerebro digital...\n")

def iniciar_aplicacion():
    """Función principal que ejecuta el ciclo de vida del programa."""
    
    mostrar_bienvenida()
    
    # 1. Obtenemos el "cerebro" (el modelo) desde el módulo de entrenamiento
    cerebro_ia = model_trainer.crear_y_entrenar_modelo()
    
    print("\n--- Sistema listo. Escribe una reseña o 'salir' ---")
    
    while True:
        try:
            entrada_usuario = input("\nReseña del cliente: ")
            
            if entrada_usuario.lower() in ['salir', 'exit']:
                print("Guardando registros... Apagando sistema.")
                break
            
            if not entrada_usuario.strip():
                print("Por favor, escribe algo válido.")
                continue
                
            # 2. IMPORTANTE: Debemos aplicar la misma limpieza que en el entrenamiento
            entrada_limpia = text_preprocessor.limpiar_texto(entrada_usuario)
            
            # 3. Predicción
            prediccion = cerebro_ia.predict([entrada_limpia])[0]
            probabilidad = cerebro_ia.predict_proba([entrada_limpia]).max()
            
            # 4. Resultado visual
            icono = "✅" if prediccion == "Positivo" else "❌"
            print(f"{icono} Clasificación: {prediccion} (Confianza: {probabilidad:.2%})")
            
        except KeyboardInterrupt:
            print("\nOperación cancelada por el usuario.")
            break
        except Exception as e:
            print(f"Ocurrió un error inesperado: {e}")

if __name__ == "__main__":
    iniciar_aplicacion()
