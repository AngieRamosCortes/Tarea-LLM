# RAG con LangChain, OpenAI y Pinecone

**Autor:** Angie Ramos  
**Materia:** Arquitecturas Empresariales  
**Fecha:** Noviembre 2025

## Sobre este Proyecto

Este proyecto implementa un sistema RAG (Retrieval-Augmented Generation) usando LangChain, OpenAI y Pinecone. Básicamente, el sistema permite hacer preguntas sobre documentos que se hayan cargado previamente, y usa inteligencia artificial para generar respuestas basadas en esa información específica.

Se realizó siguiendo los tutoriales oficiales de LangChain como parte de la materia de Arquitecturas Empresariales.

> **Nota**: Utiliza embeddings y modelos de lenguaje compatibles con OpenAI para implementar todos los conceptos del RAG.

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────┐
│                    Usuario                              │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Aplicación RAG (rag_system.py)             │
└───┬─────────────────────────────┬───────────────────────┘
    │                             │
    ▼                             ▼
┌─────────────────┐         ┌──────────────────────┐
│  OpenAI         │         │  Pinecone            │
│  - Embeddings   │◄────────┤  - Vector Store      │
│  - LLM (GPT)    │         │  - Similarity Search │
└─────────────────┘         └──────────────────────┘
```

### Componentes:

1. **LangChain**: Framework que orquesta todo el flujo del RAG
2. **OpenAI Embeddings**: Convierte texto en vectores numéricos
3. **Pinecone**: Base de datos vectorial para almacenar y buscar embeddings
4. **OpenAI LLM (GPT-4)**: Genera respuestas basadas en el contexto recuperado

## Flujo de Trabajo del RAG

1. **Carga de Documentos**: Los documentos se cargan y dividen en chunks manejables
2. **Generación de Embeddings**: Cada chunk se convierte en un vector mediante OpenAI Embeddings
3. **Almacenamiento**: Los vectores se almacenan en Pinecone
4. **Consulta del Usuario**: Cuando el usuario hace una pregunta:
   - La pregunta se convierte en un vector
   - Se buscan los documentos más relevantes en Pinecone
   - Se recuperan los chunks más similares
5. **Generación de Respuesta**: El LLM genera una respuesta usando el contexto recuperado

## Lo que Necesitas

- Python 3.8 o más reciente
- Una cuenta en OpenAI (https://platform.openai.com/)
- Una cuenta en Pinecone (https://www.pinecone.io/)
- Git

## Instalación

### 1. Clonar el Repositorio

```bash
git clone https://github.com/AngieRamosCortes/Tarea-LLM.git
cd Tarea-LLM
```

### 2. Crear un Entorno Virtual

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**MacOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar Variables de Entorno

Crea un archivo `.env` en la raíz del proyecto con las siguientes variables:

```env
OPENAI_API_KEY=tu_clave_de_openai_aqui
PINECONE_API_KEY=tu_clave_de_pinecone_aqui
```

**¿Cómo obtener las API Keys?**

- **OpenAI**: Ve a [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys) y crea una nueva clave
- **Pinecone**: Ve a [https://app.pinecone.io/](https://app.pinecone.io/), crea un proyecto y obtén tu API key
  
<img width="921" height="225" alt="image" src="https://github.com/user-attachments/assets/3f5f8940-26ce-4303-8ca6-6b9dbecf4559" />
<img width="921" height="184" alt="image" src="https://github.com/user-attachments/assets/9a60facb-4af0-4585-a618-49e56200200f" />

Luego de la creación de las llaves, creamos un entorno virtual con python -m venv venv Activamos el entorno virtual con: venv\Scripts\activate e instalamos las dependencias con pip install -r requirements.txt. Como se muestra a continuación:
<img width="921" height="510" alt="image" src="https://github.com/user-attachments/assets/20dc8984-8e63-4e7d-b6d4-145a3e55d25b" />
<img width="921" height="525" alt="image" src="https://github.com/user-attachments/assets/6aba6cfc-5c88-403a-9525-e438dbba7059" />


## Estructura del Proyecto

```
Tarea-LLM/
│
├── rag_system.py          # Script principal del sistema RAG
├── requirements.txt       # Dependencias del proyecto
├── .env                   # Variables de entorno (no se sube a GitHub)
├── .gitignore            # Archivos ignorados por Git
├── README.md             # Este archivo
├── data/                 # Carpeta para documentos de ejemplo
│   └── sample_docs.txt   # Documento de ejemplo
```

## Uso del Sistema

### Ejecución Básica

```bash
python rag_system.py
```
Ahora ejecutamos el sistema RAG con python rag_system.py
<img width="921" height="264" alt="image" src="https://github.com/user-attachments/assets/3330f5d7-cb80-4ec6-8de2-78fe3a8bd9f0" />

Inicio del sistema
<img width="921" height="162" alt="image" src="https://github.com/user-attachments/assets/7445152b-9520-4c88-a67e-508e34734ab7" />

Procesos completados
<img width="921" height="262" alt="image" src="https://github.com/user-attachments/assets/35b02416-dcbf-4ab3-864d-b71da5b8f316" />
<img width="921" height="426" alt="image" src="https://github.com/user-attachments/assets/e2fd3ec5-6809-4ffb-8362-ea20262c4d82" />

Diferente respuesta para una nueva consulta
<img width="921" height="428" alt="image" src="https://github.com/user-attachments/assets/511bacff-8952-4843-b41c-5787da994f4e" />
<img width="921" height="198" alt="image" src="https://github.com/user-attachments/assets/38db7d99-32b9-4427-8a9b-731d1121850b" />


### Ejemplo de Uso

El script incluye ejemplos de cómo:

1. **Crear e inicializar el índice en Pinecone**
2. **Cargar y procesar documentos**
3. **Realizar consultas al sistema RAG**

```python
# Ejemplo de consulta
pregunta = "¿Qué es LangChain?"
respuesta = rag_system.query(pregunta)
print(respuesta)
```

## Demostración

Para ver el sistema en acción, ejecuta:
```bash
python rag_system.py
```

El sistema mostrará:
- Inicialización y conexión con Pinecone
- Carga y procesamiento de documentos
- Ejemplos de consultas con sus respuestas
- Documentos relevantes recuperados para cada consulta

## Explicación del Código

### `rag_system.py`

El archivo principal contiene tres clases principales:

#### 1. `RAGSystem`
Clase principal que maneja todo el flujo del RAG.

**Métodos principales:**
- `setup_pinecone()`: Inicializa la conexión con Pinecone
- `load_documents()`: Carga documentos desde archivos o texto
- `create_vectorstore()`: Crea el índice vectorial en Pinecone
- `query()`: Realiza consultas al sistema RAG

#### 2. Flujo de Procesamiento

```python
# 1. Dividir documentos en chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# 2. Crear embeddings
embeddings = OpenAIEmbeddings()

# 3. Almacenar en Pinecone
vectorstore = PineconeVectorStore.from_documents(
    documents=splits,
    embedding=embeddings,
    index_name=index_name
)

# 4. Crear retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 5. Crear cadena RAG
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

## Conceptos Importantes

### ¿Qué es RAG?

RAG junta dos cosas:
- **Recuperación**: Buscar información relevante en una base de datos
- **Generación**: Usar un modelo de IA para crear respuestas usando esa info

### ¿Por qué usar RAG?

- Las respuestas están basadas en información real y actualizada
- El modelo no "alucina" tanto (inventa menos cosas)
- Puedes usar tus propios documentos sin tener que reentrenar todo el modelo
- Sale más barato que hacer fine-tuning

### Embeddings

Los embeddings son básicamente vectores (listas de números) que representan texto. Textos similares tienen vectores parecidos. OpenAI tiene modelos muy buenos para esto.

### Pinecone

Es una base de datos especializada en guardar y buscar estos vectores super rápido.

## Ejecutando las Pruebas

Para probar el sistema, simplemente ejecuta:

```bash
python rag_system.py
```

Esto ejecutará una serie de consultas de prueba que demuestran el funcionamiento del sistema RAG.

### Pruebas de Extremo a Extremo

Estas pruebas verifican que todo el flujo del RAG funcione correctamente:
- Carga de documentos
- Generación de embeddings
- Almacenamiento en Pinecone
- Recuperación de contexto relevante
- Generación de respuestas

**Ejemplo de prueba:**
```python
# El sistema debe recuperar información correcta de los documentos
pregunta = "¿Qué es LangChain?"
respuesta = rag.query(pregunta)
assert "framework" in respuesta.lower()
```

### Pruebas de Integración

Verifican que la integración con las APIs externas funcione:
- Conexión con Pinecone
- Embeddings con modelos compatibles con OpenAI
- Respuestas del modelo de lenguaje

**Ejemplo:**
```python
# Verificar conexión con Pinecone
rag.setup_pinecone()
assert rag.pc is not None
```

## Despliegue

Para desplegar este sistema en producción:

1. **Configura un servidor con Python 3.8+**
2. **Clona el repositorio en el servidor**
3. **Configura las variables de entorno** en un archivo `.env` seguro
4. **Instala las dependencias** con `pip install -r requirements.txt`
5. **Ejecuta el sistema** como servicio o mediante un scheduler

**Consideraciones importantes:**
- Asegúrate de tener créditos suficientes en las APIs de OpenAI y Pinecone
- Implementa rate limiting para controlar el uso de las APIs
- Considera usar un caché para respuestas frecuentes
- Monitorea los logs para detectar errores

## Si Algo No Funciona

**Error: "No module named 'langchain'"**
```bash
pip install -r requirements.txt
```

**Error: "Invalid API Key"**
Revisa que las claves en el `.env` estén bien copiadas.

**Error: "Index not found"**
El script crea el índice automáticamente, pero puede tardar unos segundos.

**Pinecone no conecta**
Verifica tu internet y que la API key sea válida.

## Tecnologías Usadas

* [LangChain](https://python.langchain.com/) - Framework para LLMs
* [OpenAI](https://openai.com/) - Embeddings y LLM
* [Pinecone](https://www.pinecone.io/) - Vector database
* [Python](https://www.python.org/) - Lenguaje de programación

## Recursos Adicionales

- [Documentación de LangChain](https://python.langchain.com/)
- [Tutorial de RAG en LangChain](https://python.langchain.com/docs/tutorials/rag/)
- [Documentación de Pinecone](https://docs.pinecone.io/)
- [Documentación de OpenAI](https://platform.openai.com/docs/)
- [Repositorio 1 - LangChain Basics](https://github.com/AngieRamosCortes/JupyterGuides.git)

## Autor

**Angie Ramos** - [GitHub](https://github.com/AngieRamosCortes)

Proyecto desarrollado para Arquitecturas Empresariales.

## Agradecimientos

* Al equipo de LangChain por los tutoriales
* A OpenAI y Pinecone por sus APIs
* Al profesor por la orientación en el proyecto

## Licencia

MIT License - Ver archivo [LICENSE](LICENSE) para más detalles.

Proyecto desarrollado para la materia de Arquitecturas Empresariales.


