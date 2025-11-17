"""
Sistema RAG con LangChain y Pinecone
Angie Ramos - Arquitecturas Empresariales

Implementación de Retrieval-Augmented Generation usando LangChain,
OpenAI embeddings y Pinecone como vector database.
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone, ServerlessSpec
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import time

load_dotenv()


class RAGSystem:
    """
    Sistema RAG que permite hacer consultas sobre documentos usando
    embeddings y un LLM para generar respuestas contextualizadas.
    """
    
    def __init__(self, index_name="rag-angie-ramos"):
        print("Inicializando sistema RAG...")
     
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        
        if not self.pinecone_api_key:
            raise ValueError(
                "Error: No se encontró PINECONE_API_KEY.\n"
                "Por favor, crea un archivo .env con:\n"
                "PINECONE_API_KEY=tu_clave_aqui\n"
                "OPENAI_API_KEY=tu_clave_aqui"
            )
        
        self.index_name = index_name

        print("Cargando modelo de embeddings...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        print("Configurando modelo de lenguaje...")
        model_id = "google/flan-t5-base"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.15
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)
        
        self.pc = None
        self.vectorstore = None
        self.retriever = None
        self.rag_chain = None
        
        print("Sistema RAG inicializado correctamente")
    
    def setup_pinecone(self):
        """Configura Pinecone y crea el índice si no existe"""
        print("\nConectando con Pinecone...")
        
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        
        existing_indexes = [index.name for index in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"Creando nuevo índice: {self.index_name}...")
            
            self.pc.create_index(
                name=self.index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

            print("Esperando a que el índice esté listo...")
            while not self.pc.describe_index(self.index_name).status['ready']:
                time.sleep(1)
            
            print(f"Índice {self.index_name} creado exitosamente")
        else:
            print(f"Índice {self.index_name} ya existe")
    
    def load_documents(self, text_content=None, file_path=None):
        """Carga documentos desde texto o archivo y los divide en chunks"""
        print("\nProcesando documentos...")
        
        if text_content:
            documents = [Document(page_content=text_content)]
        elif file_path:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            documents = [Document(page_content=content)]
        else:
            raise ValueError("Debe proporcionar text_content o file_path")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,      
            chunk_overlap=200,    
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        splits = text_splitter.split_documents(documents)
        print(f"Documentos divididos en {len(splits)} chunks")
        
        return splits
    
    def create_vectorstore(self, documents):
        """
        Crea el vector store en Pinecone con los documentos.
        
        Args:
            documents: Lista de documentos para almacenar
        """
        print("\n Generando embeddings con OpenAI y almacenando en Pinecone...")
  
        self.vectorstore = PineconeVectorStore.from_documents(
            documents=documents,
            embedding=self.embeddings,
            index_name=self.index_name
        )
        
        print(f"{len(documents)} documentos almacenados en Pinecone")
    
    def setup_retriever(self, k=3):
        """
        Configura el retriever para buscar documentos relevantes.
        
        Args:
            k: Número de documentos a recuperar
        """
        print("\nConfigurando retriever...")
        
        if not self.vectorstore:
            self.vectorstore = PineconeVectorStore(
                index_name=self.index_name,
                embedding=self.embeddings
            )
        
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        
        print(f"Retriever configurado (recuperará {k} documentos)")
    
    def setup_rag_chain(self):
        """
        Configura la cadena RAG completa que integra retrieval y generation.
        """
        print("\nConfigurando cadena RAG...")
        
        # Definir el prompt template simplificado para FLAN-T5
        template = """Responde esta pregunta basándote en el contexto:

Contexto: {context}

Pregunta: {question}

Respuesta:"""
        
        prompt = ChatPromptTemplate.from_template(template)
     
        def format_docs(docs):
            context = "\n".join([doc.page_content[:300] for doc in docs[:2]])
            return context
        
        self.rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("Cadena RAG configurada correctamente")
    
    def query(self, question):
        """Hace una consulta al sistema RAG y retorna la respuesta"""
        if not self.rag_chain:
            raise ValueError("La cadena RAG no está configurada.")
        
        print(f"\nPregunta: {question}")
        print("Buscando información relevante...")

        relevant_docs = self.retriever.get_relevant_documents(question)
        
        print(f"Documentos encontrados: {len(relevant_docs)}")
        for i, doc in enumerate(relevant_docs, 1):
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"   {i}. {preview}...")
     
        print("\nGenerando respuesta...")
        response = self.rag_chain.invoke(question)
        
        return response


def main():
    """
    Función principal que demuestra el uso del sistema RAG.
    """
    print("=" * 70)
    print("  SISTEMA RAG - Retrieval-Augmented Generation")
    print("  Autor: Angie Ramos | Materia: Arquitecturas Empresariales")
    print("=" * 70)
 
    rag = RAGSystem(index_name="rag-angie-ramos")
   
    rag.setup_pinecone()
   
    sample_content = """
    LangChain: Framework para Aplicaciones con LLM
    
    LangChain es un framework de código abierto diseñado para simplificar la creación de aplicaciones
    que utilizan modelos de lenguaje grande (LLM). Fue creado para facilitar el desarrollo de 
    aplicaciones que necesitan combinar LLMs con otras fuentes de datos y computación.
    
    Componentes Principales de LangChain:
    
    1. Models: LangChain proporciona interfaces para trabajar con diferentes LLMs como OpenAI GPT,
    Anthropic Claude, y otros modelos de código abierto.
    
    2. Prompts: Herramientas para gestionar, optimizar y serializar prompts de manera efectiva.
    
    3. Chains: Permiten combinar múltiples componentes para crear aplicaciones más complejas.
    Las cadenas pueden encadenar llamadas a LLMs con otras operaciones.
    
    4. Agents: Componentes que toman decisiones sobre qué acciones realizar basándose en la 
    entrada del usuario y pueden usar herramientas para completar tareas.
    
    5. Memory: Sistemas para mantener el estado entre llamadas de una cadena o agente.
    
    RAG (Retrieval-Augmented Generation):
    
    RAG es una técnica que combina la recuperación de información con la generación de texto.
    El proceso funciona en dos etapas principales:
    
    1. Retrieval (Recuperación): Cuando un usuario hace una pregunta, el sistema busca en una
    base de datos de documentos para encontrar la información más relevante. Esto se hace
    mediante embeddings (representaciones vectoriales) y búsqueda de similitud.
    
    2. Generation (Generación): Los documentos recuperados se proporcionan como contexto a un
    LLM, que genera una respuesta basada en esa información específica.
    
    Ventajas del RAG:
    
    - Reduce alucinaciones: El modelo basa sus respuestas en información real y verificable
    - Actualizable: Se puede actualizar la base de conocimientos sin reentrenar el modelo
    - Transparente: Se puede rastrear de dónde proviene la información
    - Eficiente: Más económico que fine-tuning para conocimiento específico
    
    Pinecone como Vector Database:
    
    Pinecone es una base de datos vectorial totalmente gestionada diseñada específicamente
    para aplicaciones de machine learning y búsqueda semántica. Características principales:
    
    - Alto rendimiento en búsquedas de similitud
    - Escalabilidad automática
    - Fácil integración con frameworks como LangChain
    - Soporte para índices distribuidos
    
    OpenAI Embeddings:
    
    Los embeddings de OpenAI convierten texto en vectores numéricos de alta dimensión que
    capturan el significado semántico del texto. El modelo text-embedding-3-small genera
    vectores de 1536 dimensiones que permiten calcular similitudes entre textos.
    
    Arquitectura de un Sistema RAG típico:
    
    1. Ingesta de Datos: Los documentos se cargan y se dividen en chunks manejables
    2. Generación de Embeddings: Cada chunk se convierte en un vector
    3. Almacenamiento: Los vectores se guardan en Pinecone con sus metadatos
    4. Consulta: La pregunta del usuario se convierte en vector
    5. Búsqueda: Se buscan los vectores más similares en Pinecone
    6. Generación: El LLM genera una respuesta usando el contexto recuperado
    
    Casos de Uso del RAG:
    
    - Chatbots empresariales que responden sobre documentación interna
    - Sistemas de soporte técnico que consultan manuales y guías
    - Asistentes de investigación que analizan papers académicos
    - Herramientas de análisis legal que buscan en bases de datos jurídicas
    
    Mejores Prácticas:
    
    - Dividir documentos en chunks de tamaño apropiado (1000-2000 tokens)
    - Incluir overlap entre chunks para no perder contexto
    - Usar metadata para filtrar resultados
    - Implementar re-ranking de resultados para mejor precisión
    - Monitorear y evaluar la calidad de las respuestas
    """
    
    documents = rag.load_documents(text_content=sample_content)
  
    rag.create_vectorstore(documents)
    
    rag.setup_retriever(k=3)
   
    rag.setup_rag_chain()
    
    print("\n" + "=" * 70)
    print("  EJEMPLOS DE CONSULTAS AL SISTEMA RAG")
    print("=" * 70)
    
    preguntas = [
        "¿Qué es LangChain y para qué sirve?",
        "Explica cómo funciona el proceso RAG",
        "¿Cuáles son las ventajas de usar RAG?",
        "¿Qué papel juega Pinecone en un sistema RAG?"
    ]
    
    for i, pregunta in enumerate(preguntas, 1):
        print(f"\n{'─' * 70}")
        print(f"CONSULTA {i}/{len(preguntas)}")
        print(f"{'─' * 70}")
        
        respuesta = rag.query(pregunta)
        
        print(f"\nRespuesta:")
        print(f"{respuesta}")
        print()
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETADA EXITOSAMENTE")
    print("=" * 70)
    print("\nEl sistema RAG está listo para usar!")
    print("   Puedes modificar el código para:")
    print("   - Cargar tus propios documentos")
    print("   - Hacer diferentes tipos de preguntas")
    print("   - Ajustar parámetros como chunk_size o número de documentos recuperados")


if __name__ == "__main__":
    main()
