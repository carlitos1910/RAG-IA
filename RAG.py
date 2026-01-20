import os
import json
import numpy as np
from typing import List, Dict, Any
from datetime import datetime
from sentence_transformers import SentenceTransformer
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import aiosqlite
import asyncio

# Configuración
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

app = FastAPI(title="Sistema RAG Comunidad Quintero")

class OllamaRAGSystem:
    def init(self, db_path: str = "knowledge_base.db"):
        self.db_path = db_path
        self.embedding_model = EMBEDDING_MODEL
        self.ollama_url = OLLAMA_URL
        self.init_database()
        
    def init_database(self):
        """Inicializa la base de datos SQLite"""
        with aiosqlite.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    category TEXT,
                    embedding BLOB,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT UNIQUE,
                    data TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
    
    async def add_knowledge_chunk(self, content: str, category: str, metadata: Dict = None):
        """Añade un chunk de conocimiento a la base de datos"""
        embedding = self.embedding_model.encode(content).tobytes()
        
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("""
                INSERT INTO knowledge_chunks (content, category, embedding, metadata)
                VALUES (?, ?, ?, ?)
            """, (content, category, embedding, json.dumps(metadata or {})))
            await conn.commit()
    
    async def search_similar_chunks(self, query: str, top_k: int = 5, threshold: float = 0.5):
        """Busca chunks similares usando embeddings"""
        query_embedding = self.embedding_model.encode(query)
        
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute("SELECT id, content, embedding, metadata FROM knowledge_chunks")
            rows = await cursor.fetchall()
        
        results = []
        for row in rows:
            chunk_embedding = np.frombuffer(row['embedding'], dtype=np.float32)
            similarity = np.dot(query_embedding, chunk_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embedding)
            )
            
            if similarity > threshold:
                results.append({
                    'id': row['id'],
                    'content': row['content'],
                    'similarity': float(similarity),
                    'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                })
        
        # Ordenar por similitud y limitar resultados
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:top_k]
    
    async def call_ollama(self, prompt: str, model: str = "llama3.2:3b") -> str:
        """Llama al modelo Ollama localmente"""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9,
                        "num_predict": 500
                    }
                },
                timeout=30
            )
            
            if response.status_code == 200:
                return response.
json()["response"]
            else:
                return f"Error al llamar a Ollama: {response.status_code}"
                
        except requests.exceptions.RequestException as e:
            return f"Error de conexión con Ollama: {str(e)}"
    
    async def generate_response(self, query: str, context: List[Dict] = None) -> Dict:
        """Genera respuesta usando RAG con Ollama"""
        # 1. Buscar información relevante
        if not context:
            context = await self.search_similar_chunks(query)
        
        # 2. Construir contexto
        context_text = "\n".join([f"{i+1}. {chunk['content']}" for i, chunk in enumerate(context)])
        
        # 3. Crear prompt optimizado para español
        prompt = self.create_spanish_prompt(query, context_text)
        
        # 4. Llamar a Ollama
        response = await self.call_ollama(prompt)
        
        return {
            "response": response,
            "context_used": context,
            "prompt": prompt,
            "timestamp": datetime.now().isoformat()
        }
    
    def create_spanish_prompt(self, query: str, context: str) -> str:
        """Crea prompt en español optimizado para Ollama"""
        return f"""Eres un asistente comunitario especializado en ayudar a adultos mayores 
        vulnerables en Quintero, Santiago de Cuba. Responde en español de manera clara, 
        compasiva y práctica.

INFORMACIÓN DEL CONTEXTO (Comunidad Quintero):
{context}

PREGUNTA DEL USUARIO: {query}

INSTRUCCIONES PARA LA RESPUESTA:
1. Sé empático y comprensivo
2. Basa tu respuesta en la información del contexto
3. Si no hay información suficiente, reconócelo honestamente
4. Sugiere soluciones prácticas dentro del contexto cubano
5. Mantén un tono esperanzador pero realista
6. Incluye detalles específicos cuando sea posible

RESPUESTA (en español, formato claro y directo):
"""
    
    async def initialize_with_base_knowledge(self):
        """Inicializa la base de datos con conocimiento base"""
        base_knowledge = [
            {
                "content": "En Quintero, Boniato hay 75 adultos mayores de 71+ años, el grupo más vulnerable",
                "category": "demografia",
                "metadata": {"fuente": "conteo_agosto_2025"}
            },
            {
                "content": "Pablo (85 años) y Ana María (77 años) viven solos, ingresos totales 6700 pesos mensuales",
                "category": "caso_especifico",
                "metadata": {"caso": "pablo_ana"}
            },
            {
                "content": "Problemas principales: vivienda en mal estado, falta de medicamentos, precios elevados",
                "category": "problemas",
                "metadata": {"prioridad": "alta"}
            }
        ]
        
        for item in base_knowledge:
            await self.add_knowledge_chunk(
                content=item["content"],
                category=item["category"],
                metadata=item.get("metadata", {})
            )

# Inicializar el sistema
rag_system = OllamaRAGSystem()

@app.on_event("startup")
async def startup_event():
    """Inicializar el sistema al arrancar"""
    await rag_system.initialize_with_base_knowledge()
    print("✅ Sistema RAG inicializado con conocimiento base")

# Modelos Pydantic
class QueryRequest(BaseModel):
    question: str
    user_role: str = "ciudadano"
    include_context: bool = False

class UpdateRequest(BaseModel):
    content: str
    category: str
    metadata: Dict[str, Any] = None

class ExternalUpdate(BaseModel):
    type: str
    data: Dict[str, Any]
    source: str

# Endpoints
@app.post("/api/query")
async def query_endpoint(request: QueryRequest):
    """Endpoint principal para consultas"""
    try:
        result = await rag_system.generate_response(request.question)
        
        response_data = {
            "answer": result["response"],
            "timestamp": result["timestamp"]
        }
        
        if request.include_context:
            response_data["context"] = [
                {
                    "content": chunk["content"],
"similarity": chunk["similarity"]
                }
                for chunk in result["context_used"]
            ]
        
        return response_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando consulta: {str(e)}")

@app.post("/api/update")
async def update_knowledge(request: UpdateRequest):
    """Añade nuevo conocimiento al sistema"""
    try:
        await rag_system.add_knowledge_chunk(
            content=request.content,
            category=request.category,
            metadata=request.metadata
        )
        return {"status": "success", "message": "Conocimiento añadido correctamente"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error actualizando conocimiento: {str(e)}")

@app.post("/api/update/external")
async def external_update(request: ExternalUpdate):
    """Actualiza desde fuentes externas"""
    try:
        # Procesar según el tipo de actualización
        if request.type == "caso_actualizado":
            contenido = f"Caso actualizado: {json.dumps(request.data, ensure_ascii=False)}"
            categoria = "caso_actualizacion"
        
        elif request.type == "nuevo_recurso":
            contenido = f"Nuevo recurso disponible: {request.data.get('descripcion', '')}"
            categoria = "recursos"
        
        elif request.type == "cambio_demografico":
            contenido = f"Cambio demográfico: {request.data.get('detalles', '')}"
            categoria = "demografia"
        
        else:
            contenido = f"Actualización general: {json.dumps(request.data, ensure_ascii=False)}"
            categoria = "general"
        
        # Añadir al sistema
        await rag_system.add_knowledge_chunk(
            content=contenido,
            category=categoria,
            metadata={
                "fuente": request.source,
                "tipo": request.type,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        return {"status": "success", "message": "Actualización externa procesada"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en actualización externa: {str(e)}")

@app.get("/api/stats")
async def get_stats():
    """Obtiene estadísticas del sistema"""
    async with aiosqlite.connect(rag_system.db_path) as conn:
        cursor = await conn.execute("SELECT COUNT(*) as total FROM knowledge_chunks")
        total_chunks = (await cursor.fetchone())[0]
        
        cursor = await conn.execute("SELECT COUNT(DISTINCT category) as categories FROM knowledge_chunks")
        total_categories = (await cursor.fetchone())[0]
    
    return {
        "total_chunks": total_chunks,
        "total_categories": total_categories,
        "ollama_status": "active",
        "last_updated": datetime.now().isoformat()
    }

@app.get("/api/health")
async def health_check():
    """Endpoint de salud del sistema"""
    try:
        # Verificar Ollama
        ollama_response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        ollama_ok = ollama_response.status_code == 200
        
        # Verificar base de datos
        db_ok = os.path.exists(rag_system.db_path)
        
        return {
            "status": "healthy" if ollama_ok and db_ok else "degraded",
            "ollama": "connected" if ollama_ok else "disconnected",
            "database": "connected" if db_ok else "disconnected",
            "timestamp": datetime.now().isoformat()
        }
    except:
        return {"status": "unhealthy", "timestamp": datetime.now().isoformat()}

if name == "main":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
