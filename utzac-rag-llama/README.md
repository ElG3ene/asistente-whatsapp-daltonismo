# Asistente acad�mico UTZAC

P�gina web de preguntas y respuestas para estudiantes. El backend recupera contenido de los documentos en `data/` con TF-IDF (ligero para Render Free) y genera respuestas con Hugging Face Inference.

## Despliegue en Render

Crear un Web Service desde este repositorio y configurar **Root Directory** como `utzac-rag-llama`. Render detecta el `Dockerfile`. Seleccionar el plan de instancia **Free**. El servicio duerme despu�s de 15 minutos sin visitas y tarda un poco en despertar.

Agrega `HF_TOKEN` como variable secreta del servicio desde un token de Hugging Face con acceso a Inference Providers y el permiso necesario de inferencia. Opcionalmente, `LLAMA_MODEL` permite fijar el modelo; por defecto se usa `meta-llama/Llama-3.2-3B-Instruct`. Sin token, la p�gina y la b�squeda de fuentes funcionan, pero el texto generativo indicar� que falta configurar la IA.

## Archivos principales

- `app.py`: API FastAPI (`/ask`, `/health`) y p�gina web `/`.
- `rag_utils.py`: divide los documentos y busca fragmentos pertinentes con TF-IDF.
- `frontend/index.html`: chat web adaptable a m�vil.
- `data/`: cuatro materiales del curso y el resumen del proyecto extra�do del PDF.

El asistente debe responder en espa�ol usando solo los documentos recuperados. Si no encuentra informaci�n pertinente, debe indicarlo y no inventar.

## Desarrollo local

```bash
pip install -r requirements.txt
# PowerShell: $env:HF_TOKEN="tu_token"
uvicorn app:app --reload --port 7860
```

Abre `http://localhost:7860/`. La API queda en `/docs` y el estado en `/health`.

