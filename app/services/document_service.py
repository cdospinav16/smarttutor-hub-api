import uuid
from datetime import datetime
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from app.config import Config
from app.services.chroma_service import ChromaService


class DocumentService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model=Config.EMBEDDING_MODEL)
        self.chroma_service = ChromaService()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
        self.uploads_dir = Config.UPLOADS_DIR
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_uploaded_file(self, file_content: bytes, filename: str) -> Tuple[str, str]:
        file_id = str(uuid.uuid4())
        safe_filename = f"{file_id}_{filename}"
        file_path = self.uploads_dir / safe_filename
        
        with open(file_path, "wb") as f:
            f.write(file_content)
        
        return file_id, str(file_path)

    def process_pdf(self, file_path: str, file_id: str, filename: str) -> int:
        loader = PyPDFLoader(file_path)
        pages = loader.load_and_split()
        
        full_text = "\n".join([page.page_content for page in pages])
        full_text = self._clean_text(full_text)
        
        chunks = self.text_splitter.split_text(full_text)
        
        if not chunks:
            raise ValueError("No se pudo extraer texto del PDF")
        
        embeddings = self.embeddings.embed_documents(chunks)
        
        ids = [f"{file_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {"document_id": file_id, "filename": filename, "chunk_index": i}
            for i in range(len(chunks))
        ]
        
        self.chroma_service.add_documents(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        
        return len(chunks)

    def _clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = " ".join(text.split())
        
        return text

    def get_all_documents(self) -> List[dict]:
        all_data = self.chroma_service.get_all_documents()
        
        documents_dict = {}
        
        if all_data and all_data.get("ids"):
            for i, doc_id in enumerate(all_data["ids"]):
                metadata = all_data.get("metadatas", [{}])[i]
                doc_id_part = metadata.get("document_id", "")
                
                if doc_id_part and doc_id_part not in documents_dict:
                    documents_dict[doc_id_part] = {
                        "id": doc_id_part,
                        "filename": metadata.get("filename", "unknown"),
                        "num_chunks": 0,
                        "uploaded_at": datetime.now().isoformat(),
                        "status": "indexed"
                    }
                
                if doc_id_part in documents_dict:
                    documents_dict[doc_id_part]["num_chunks"] += 1
        
        return list(documents_dict.values())

    def delete_document(self, document_id: str) -> bool:
        all_data = self.chroma_service.get_all_documents()
        
        if not all_data or not all_data.get("ids"):
            return False
        
        ids_to_delete = []
        
        for i, doc_id in enumerate(all_data["ids"]):
            metadata = all_data.get("metadatas", [{}])[i]
            if metadata.get("document_id") == document_id:
                ids_to_delete.append(doc_id)
        
        if not ids_to_delete:
            return False
        
        try:
            self.chroma_service.collection.delete(ids=ids_to_delete)
            
            for file_path in self.uploads_dir.iterdir():
                if file_path.name.startswith(document_id):
                    try:
                        file_path.unlink()
                    except Exception:
                        pass
            
            return True
        except Exception:
            return False