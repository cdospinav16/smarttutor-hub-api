import logging
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import Config
from app.models.schemas import (
    UploadResponse,
    QuestionRequest,
    AnswerResponse,
    DocumentResponse,
    SourceChunk
)
from app.services.document_service import DocumentService
from app.rag.retriever import RAGService

router = APIRouter()

document_service = DocumentService()
rag_service = RAGService()

logger = logging.getLogger(__name__)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    file_ext = file.filename.lower().split('.')[-1] if '.' in file.filename else ''
    if f".{file_ext}" not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Solo se permiten archivos: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )
    
    if file.size and file.size > Config.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"El archivo excede el tamaño máximo de {Config.MAX_UPLOAD_SIZE / (1024*1024)}MB"
        )
    
    try:
        file_content = await file.read()
        
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="El archivo está vacío")
        
        file_id, file_path = document_service.save_uploaded_file(file_content, file.filename)
        
        num_chunks = document_service.process_pdf(file_path, file_id, file.filename)
        
        logger.info(f"Documento procesado: {file.filename} con {num_chunks} chunks")
        
        return UploadResponse(
            message="Documento cargado y procesado correctamente",
            document_id=file_id,
            filename=file.filename
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error al procesar documento: {str(e)}")
        raise HTTPException(status_code=500, detail="Error al procesar el documento")


@router.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía")
    
    try:
        answer, sources = rag_service.answer_question(
            request.question, 
            top_k=request.top_k
        )
        
        source_chunks = [
            SourceChunk(chunk_text=src["chunk_text"], score=src["score"])
            for src in sources
        ]
        
        return AnswerResponse(
            answer=answer,
            sources=source_chunks,
            question=request.question
        )
        
    except Exception as e:
        logger.error(f"Error al procesar pregunta: {str(e)}")
        raise HTTPException(status_code=500, detail="Error al procesar la pregunta")


@router.get("/documents", response_model=List[DocumentResponse])
async def list_documents():
    try:
        documents = document_service.get_all_documents()
        
        return [
            DocumentResponse(
                id=doc["id"],
                filename=doc["filename"],
                uploaded_at=doc.get("uploaded_at", ""),
                num_chunks=doc.get("num_chunks", 0),
                status=doc.get("status", "unknown")
            )
            for doc in documents
        ]
        
    except Exception as e:
        logger.error(f"Error al listar documentos: {str(e)}")
        raise HTTPException(status_code=500, detail="Error al listar documentos")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    try:
        success = document_service.delete_document(document_id)
        
        if not success:
            raise HTTPException(status_code=404, detail="Documento no encontrado")
        
        return {"message": "Documento eliminado correctamente", "document_id": document_id}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error al eliminar documento: {str(e)}")
        raise HTTPException(status_code=500, detail="Error al eliminar el documento")