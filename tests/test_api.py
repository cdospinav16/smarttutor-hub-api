import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

client = TestClient(app)


class TestHealthEndpoints:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_root_endpoint(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()


class TestUploadEndpoint:
    @patch('app.services.document_service.DocumentService.save_uploaded_file')
    @patch('app.services.document_service.DocumentService.process_pdf')
    def test_upload_pdf_success(self, mock_process, mock_save):
        mock_save.return_value = ("test-id", "/tmp/test.pdf")
        mock_process.return_value = 5

        with open("tests/test_sample.pdf", "wb") as f:
            f.write(b"PDF content")

        with open("tests/test_sample.pdf", "rb") as f:
            response = client.post(
                "/api/upload",
                files={"file": ("test.pdf", f, "application/pdf")}
            )

        assert response.status_code == 200
        assert response.json()["message"] == "Documento cargado y procesado correctamente"

    def test_upload_invalid_extension(self):
        with open("tests/test_sample.txt", "w") as f:
            f.write("text content")

        with open("tests/test_sample.txt", "rb") as f:
            response = client.post(
                "/api/upload",
                files={"file": ("test.txt", f, "text/plain")}
            )

        assert response.status_code == 400
        assert "Solo se permiten archivos" in response.json()["detail"]

    def test_upload_empty_file(self):
        response = client.post(
            "/api/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")}
        )

        assert response.status_code == 400


class TestAskEndpoint:
    @patch('app.rag.retriever.RAGService.answer_question')
    def test_ask_question_success(self, mock_answer):
        mock_answer.return_value = (
            "Esta es una respuesta de prueba",
            [{"chunk_text": "Fragmento relevante", "score": 0.9}]
        )

        response = client.post(
            "/api/ask",
            json={"question": "¿Qué contiene el documento?"}
        )

        assert response.status_code == 200
        assert "answer" in response.json()
        assert "sources" in response.json()

    def test_ask_empty_question(self):
        response = client.post(
            "/api/ask",
            json={"question": ""}
        )

        assert response.status_code == 400
        assert "vacía" in response.json()["detail"]

    def test_ask_question_missing_field(self):
        response = client.post(
            "/api/ask",
            json={}
        )

        assert response.status_code == 422


class TestDocumentsEndpoint:
    @patch('app.services.document_service.DocumentService.get_all_documents')
    def test_list_documents_success(self, mock_get):
        mock_get.return_value = [
            {
                "id": "doc-1",
                "filename": "test.pdf",
                "uploaded_at": "2024-01-01T00:00:00",
                "num_chunks": 5,
                "status": "indexed"
            }
        ]

        response = client.get("/api/documents")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    @patch('app.services.document_service.DocumentService.delete_document')
    def test_delete_document_success(self, mock_delete):
        mock_delete.return_value = True

        response = client.delete("/api/documents/test-id")
        assert response.status_code == 200

    def test_delete_document_not_found(self):
        response = client.delete("/api/documents/nonexistent-id")
        assert response.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])