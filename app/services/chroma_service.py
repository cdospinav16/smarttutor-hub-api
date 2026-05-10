import chromadb
from chromadb.config import Settings
from typing import List, Tuple, Optional
import os


class ChromaService:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "chroma_db"),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = "smarttutor_documents"
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        try:
            return self.client.get_collection(name=self.collection_name)
        except Exception:
            return self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "SmartTutor Hub document embeddings"}
            )

    def add_documents(self, ids: List[str], embeddings: List[List[float]], documents: List[str], metadatas: List[dict]):
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def similarity_search(self, query_embedding: List[float], top_k: int = 4) -> Tuple[List[str], List[float]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        return documents, distances

    def get_all_documents(self) -> List[dict]:
        try:
            return self.collection.get()
        except Exception:
            return {"ids": [], "metadatas": [], "documents": []}

    def delete_document(self, doc_id: str) -> bool:
        try:
            self.collection.delete(ids=[doc_id])
            return True
        except Exception:
            return False

    def get_collection_count(self) -> int:
        return self.collection.count()