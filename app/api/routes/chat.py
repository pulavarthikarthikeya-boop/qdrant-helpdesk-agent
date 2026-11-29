"""Customer-support chat endpoint backed by Qdrant retrieval and grounded answering."""

from fastapi import APIRouter, Request

from app.core.errors import ServiceNotReadyError
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a help-desk question",
)
async def chat_endpoint(request: Request, payload: ChatRequest) -> ChatResponse:
    """Retrieve relevant notes from Qdrant, refine weak queries once, and answer safely."""
    ready = bool(getattr(request.app.state, "ready", False))
    retrieval_service = getattr(request.app.state, "retrieval_service", None)
    answer_service = getattr(request.app.state, "answer_service", None)

    if not ready or retrieval_service is None or answer_service is None:
        raise ServiceNotReadyError(
            "Help-desk services are not ready yet. Please try again shortly."
        )

    retrieval_result = retrieval_service.retrieve(payload.question)
    return answer_service.generate_answer(
        question=payload.question,
        retrieval=retrieval_result,
        conversation_id=payload.conversation_id,
    )
