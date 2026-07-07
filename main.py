import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os
import os
from datetime import datetime
from data_loader import load_chunk_pdf, embed_text
from vector_db import QdrantStorage
from custom_types import RAGSearchResult, RAGChunkAndSRC, RAGUpsertResult, RAGQueryResult


load_dotenv()
 
inngest_client = inngest.Inngest(
    app_id = "rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSRC:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_chunk_pdf(pdf_path)
        return RAGChunkAndSRC(chunks=chunks, source_id=source_id)
    
    def _upsert(chunks_and_src: RAGChunkAndSRC) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_text(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, 'text': chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx))
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src))
    return inngest.model_dump()




app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])