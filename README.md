# Copiloto de Reposición para Tiendas

Un comerciante sabe cuánto vendió, pero no cuánto pedir. Esta aplicación pronostica la demanda de la próxima semana, calcula la cantidad a comprar y la explica en lenguaje sencillo.

**Demo:** https://main.d1rtncu8clu1fq.amplifyapp.com

Proyecto para el Hackathon AWS desde Cero de Código Facilito. Reto 1: Copilotos inteligentes.

## Qué hace

- Muestra los 10 productos principales de una tienda de ejemplo: ventas de las últimas 8 semanas, venta esperada y cantidad a pedir.
- Recalcula el pedido cuando cambias el stock actual.
- Explica el plan de compra con Amazon Bedrock.
- Permite subir tus propias ventas en CSV y obtener el pronóstico **sin reentrenar el modelo**. El archivo no se guarda.

El CSV necesita las columnas `fecha`, `producto` y `cantidad`, con al menos 5 semanas completas. Hay un [archivo de ejemplo](frontend/ejemplo.csv) con datos inventados.

## Arquitectura

```mermaid
flowchart LR
    U[Comerciante] --> A[AWS Amplify<br/>web estática]
    U --> G[API Gateway<br/>límite de peticiones]
    G --> L[AWS Lambda]
    L --> E[SageMaker<br/>endpoint serverless]
    L --> B[Amazon Bedrock<br/>Nova Micro]

    subgraph Entrenamiento
        C[CSV anonimizado] --> S[Amazon S3]
        S --> T[SageMaker<br/>training job XGBoost]
        T --> M[Modelo en S3]
    end
    M --> E
```

| Servicio | Para qué se usa |
|---|---|
| Amazon SageMaker | Entrena un modelo XGBoost y lo sirve en un endpoint serverless |
| Amazon Bedrock (Nova Micro) | Explica el plan de compra |
| AWS Lambda | Lee el CSV, calcula las variables, aplica las reglas y calcula el pedido |
| Amazon API Gateway | API pública con límite de 2 peticiones por segundo |
| AWS Amplify | Publica la web |
| Amazon S3 | Guarda los datos de entrenamiento y el modelo |
| AWS IAM | Permisos de cada componente |

No hay servidores encendidos: el entrenamiento se apaga al terminar y la inferencia se cobra por uso.

## Decisiones de diseño

- **El código calcula, el modelo de lenguaje explica.** El pedido es `venta esperada − stock`; Bedrock no hace operaciones.
- **El modelo trabaja con proporciones**, no con unidades ni con identificadores de producto, por eso sirve para productos que no vio al entrenar.
- **Regla de negocio:** la venta esperada nunca supera la mejor de las últimas 4 semanas, para que una venta grande y aislada no infle el pedido.
- **Una sola definición de variables** (`backend/features.py`) para entrenar y para predecir.

## Resultados

Prueba sobre las últimas 6 semanas de ventas reales de 50 productos (300 casos), que no se usaron para entrenar ni para detener el entrenamiento. El error es el promedio de unidades de diferencia por producto y semana.

| Método | Error medio |
|---|---|
| Predecir siempre cero | 2.46 |
| **Modelo + regla de negocio** | **3.30** |
| Modelo solo | 4.03 |
| Promedio de las últimas 4 semanas | 4.06 |

Cómo leer estas cifras:

- La mejora frente al promedio (19%) viene de **combinar el modelo con la regla**; el modelo solo rinde casi igual que el promedio.
- La regla se definió después de observar esas semanas de prueba, así que el resultado puede ser optimista.
- "Predecir siempre cero" tiene menos error porque muchos productos pasan semanas sin venderse, pero no sirve para reponer.

## Limitaciones

- Es un prototipo: la persona decide la compra.
- Cuando las ventas de un producto van en subida, el pronóstico se queda corto.
- La precisión solo se midió con datos de una tienda.
- El entrenamiento y la actualización del modelo son manuales.

## Datos y privacidad

El modelo se entrenó con ventas reales usadas con autorización, anonimizadas al extraerlas (sin clientes, precios ni nombre de la empresa, y con cantidades reescaladas), más series inventadas de venta estable para entrenamiento y validación. Los datos reales **no** están en este repositorio.

## Reproducirlo

Requisitos: Python 3.13 o superior, credenciales de AWS y acceso a Bedrock en `us-east-1`. Se necesita un CSV propio con varios meses de ventas (el ejemplo es demasiado corto para entrenar).

```bash
pip install -r requirements.txt
python ml/train.py ventas.csv      # entrena y publica el endpoint
python ml/evaluate.py ventas.csv   # compara contra los métodos simples
python backend/deploy.py ventas.csv  # publica Lambda, API y web
```

Estos comandos crean recursos con costo en tu cuenta de AWS.

## Estructura

| Carpeta | Contenido |
|---|---|
| `backend/` | API, variables del modelo y despliegue |
| `frontend/` | Web y CSV de ejemplo |
| `ml/` | Extracción anonimizada, entrenamiento, evaluación y datos inventados |
| `docs/` | Guion del video |

## Siguiente paso

Reentrenamiento automático: subir ventas a S3, lanzar el entrenamiento y actualizar el endpoint, con inicio de sesión.
