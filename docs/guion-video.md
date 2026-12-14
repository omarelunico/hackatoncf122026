# Guion del video (unos 4 minutos, máximo 5)

Antes de grabar: abrir la web y hacer una carga de prueba para activar el modelo. No mostrar el número de cuenta de AWS ni archivos privados.

## 0:00 El problema

"Un comerciante sabe cuánto vendió, pero no cuánto pedir. Si pide de menos, pierde ventas; si pide de más, inmoviliza su dinero. Creamos el Copiloto de Reposición: subes tus ventas y te dice qué pedir esta semana."

## 0:30 Demo con la tienda de ejemplo

"Esta tienda de repuestos usa ventas reales, anonimizadas y reescaladas. Veo las últimas 8 semanas, la venta esperada y lo que debo pedir. Si cambio mi stock, el pedido se recalcula."

Pulsar "Explicar mi plan de compra".

"Bedrock lo explica en lenguaje sencillo. No calcula las cantidades: eso lo hace el código, para que no invente números."

## 1:30 Subir un CSV

"Cualquier comerciante puede subir sus ventas, sin reentrenar. La bujía se vende estable: pide 30. La correa tuvo un pico aislado de 60 y no se deja arrastrar. La plumilla dejó de venderse: pide cero."

## 2:30 Arquitectura (mostrar el diagrama del README)

"La web está en Amplify. API Gateway limita las peticiones y llama a Lambda. Lambda consulta un modelo XGBoost en SageMaker Serverless y luego Amazon Bedrock con Nova Micro. Los datos de entrenamiento y el modelo están en S3, con permisos controlados por IAM. No hay servidores encendidos."

## 3:20 Resultados y límites

"En 6 semanas que no se usaron para entrenar, el error fue de 3.3 unidades por producto, contra 4.1 de un promedio simple. La mejora viene de combinar el modelo con una regla de negocio. Cuando un producto va en subida todavía se queda corto, y las ventas muy salteadas siguen siendo difíciles."

## 4:00 Cierre

"El siguiente paso es el reentrenamiento automático. Un experto construye el modelo una vez y cualquier comerciante lo usa con un archivo."
