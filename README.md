# SmartTutor Hub Backend API

## Descripción

Backend basado en FastAPI con implementación RAG (Retrieval Augmented Generation) para un asistente académico inteligente.

## Stack Tecnológico

- **Framework**: FastAPI
- **Lenguaje**: Python 3.11+
- **IA/LLM**: OpenAI (GPT-4o-mini)
- **Embeddings**: OpenAI text-embedding-3-small
- **Base Vectorial**: ChromaDB
- **Procesamiento PDF**: PyPDFLoader

## Estructura del Proyecto

```
backend-api/
├── app/
│   ├── api/
│   │   └── routes.py          # Endpoints de la API
│   ├── rag/
│   │   └── retriever.py        # Pipeline RAG
│   ├── services/
│   │   ├── document_service.py # Procesamiento de documentos
│   │   └── chroma_service.py   # Gestor de ChromaDB
│   ├── models/
│   │   └── schemas.py          # Modelos Pydantic
│   ├── main.py                 # Aplicación FastAPI
│   └── uploads/                # Archivos subidos
├── chroma_db/                  # Base de datos vectorial
├── requirements.txt
├── .env
└── README.md
```

## Instalación

1. Crear entorno virtual:
```bash
python -m venv venv
```

2. Activar entorno virtual:
```bash
# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Configurar variables de entorno:
Editar el archivo `.env` y agregar tu API key de OpenAI:
```
OPENAI_API_KEY=tu_api_key_aqui
```

## Ejecutar el Servidor

```bash
uvicorn app.main:app --reload
```

El servidor estará disponible en: `http://localhost:8000`

## Documentación API

Swagger UI: `http://localhost:8000/docs`

## Endpoints

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/api/documents` | Listar documentos |
| POST | `/api/upload` | Subir PDF |
| POST | `/api/ask` | Preguntar al sistema |
| DELETE | `/api/documents/{id}` | Eliminar documento |

## Uso de la API

### Subir documento PDF

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -F "file=@documento.pdf"
```

### Hacer una pregunta

```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué contiene el documento?"}'
```

### Listar documentos

```bash
curl -X GET "http://localhost:8000/api/documents"
```

### Eliminar documento

```bash
curl -X DELETE "http://localhost:8000/api/documents/{document_id}"
```

## Flujo RAG

```
PDF → Extracción de texto → Chunking → Embeddings → ChromaDB
                                                            ↓
Usuario → Pregunta → Embedding → Búsqueda semántica → LLM → Respuesta
```

## Configuración

Editar `app/config.py` para ajustar:

- **Chunk size**: 1000 caracteres
- **Chunk overlap**: 200 caracteres
- **Top K retrieval**: 4 fragmentos
- **Modelos**: text-embedding-3-small, gpt-4o-mini
- **CORS_ORIGINS**: Configurable en `.env`

### Variables de entorno (.env)

```env
OPENAI_API_KEY=tu_api_key
CORS_ORIGINS=http://localhost:3000
LOG_LEVEL=INFO
```

## Testing

```bash
pytest tests/ -v
```

## Buenas Prácticas Implementadas

- Arquitectura limpia (routes → services → models)
- Configuración centralizada en `config.py`
- Logging estructurado
- Manejo de excepciones global
- Validación de entrada en endpoints
- Tests básicos incluidos
- `.gitignore` configurado