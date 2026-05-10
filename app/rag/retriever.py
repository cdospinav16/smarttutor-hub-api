from typing import List, Tuple
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from app.services.chroma_service import ChromaService


class RAGService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        self.chroma_service = ChromaService()

    def retrieve_context(self, question: str, top_k: int = 4) -> Tuple[List[str], List[float]]:
        query_embedding = self.embeddings.embed_query(question)
        documents, distances = self.chroma_service.similarity_search(query_embedding, top_k)
        
        return documents, distances

    def generate_answer(self, question: str, context_docs: List[str], distances: List[float]) -> Tuple[str, List[dict]]:
        if not context_docs or not context_docs[0].strip():
            return "No encontré información suficiente en los documentos cargados para responder a esta pregunta. Por favor, asegúrate de haber cargado documentos relevantes.", []

        context = "\n\n".join([f"--- Fragmento {i+1} ---\n{doc}" for i, doc in enumerate(context_docs)])

        prompt = f"""Eres un asistente académico especializado. Responde a la pregunta del usuario utilizando ÚNICAMENTE la información proporcionada en los fragmentos de documentos.

Si la información de los fragmentos NO es suficiente para responder, indica que no tienes información suficiente.

Contexto de los documentos:
{context}

Pregunta: {question}

Instrucciones:
1. Responde de forma clara y concisa
2. Usa información de los fragmentos proporcionados
3. Cita las fuentes cuando sea posible
4. Si no hay información suficiente, indícalo"""

        response = self.llm.invoke(prompt)
        answer = response.content if hasattr(response, 'content') else str(response)

        sources = []
        for i, (doc, score) in enumerate(zip(context_docs, distances)):
            sources.append({
                "chunk_text": doc[:500] + "..." if len(doc) > 500 else doc,
                "score": float(1 - score)
            })

        return answer, sources

    def answer_question(self, question: str, top_k: int = 4) -> Tuple[str, List[dict]]:
        context_docs, distances = self.retrieve_context(question, top_k)
        answer, sources = self.generate_answer(question, context_docs, distances)
        
        return answer, sources