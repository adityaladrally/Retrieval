from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse,HTMLResponse,RedirectResponse
from typing import Optional
from services.qdrant_handler import QdrantHandler
from agents.email_keyword_extractor_agent import EmailKeywordExtractorAgent
from schemas.schemas import SearchRequest
import pandas as pd
import io,time
import json
from configparser import ConfigParser

config = ConfigParser()
config.read('config/config.ini')

router = APIRouter()
qdrant = QdrantHandler(embedding_model='BAAI/bge-base-en-v1.5', embedding_type='fastembed')
email_keyword_agent = EmailKeywordExtractorAgent()

@router.post('/search')
def search(req: SearchRequest, csv_output: Optional[bool] = False):
    """Search for similar contacts in the collection.

    Parameters:
    - csv_output: If True, returns results as a downloadable CSV file.
    - json_download: If True and csv_output is False, returns results as a downloadable JSON file.
    Otherwise, returns a normal JSON response body.
    """
    try:
        # If metadata filters are provided, pass them via kwargs
        kwargs = {}
        # if req.metadata_filters:
        #     kwargs.update(req.metadata_filters)

        results = qdrant.get_chunks_with_similarity_score(
            collection_name=config['Qdrant']['collection_name'],
            text=email_keyword_agent.run_agent(req.query),
            k=req.k,
            **kwargs
        )

        # Prepare list of dicts for DataFrame
        out = []
        for pt in results:
            row = {
                'id': pt.id,
                'score': pt.score,
            }
            if isinstance(pt.payload, dict):
                row.update(pt.payload)
            else:
                row['payload'] = pt.payload
            out.append(row)

        # If csv_output is True, return CSV file
        if csv_output:
            df = pd.DataFrame(out)
            stream = io.StringIO()
            df.to_csv(stream, index=False)
            stream.seek(0)
            return StreamingResponse(stream, media_type="text/csv", headers={
                "Content-Disposition": f"attachment; filename={config['Qdrant']['collection_name']}_search_results.csv"
            })

        # If json_download is True (and not CSV), return downloadable JSON file
        if not csv_output:
            payload = {"status": "ok", "results": out}
            json_str = json.dumps(payload, ensure_ascii=False)
            byte_stream = io.BytesIO(json_str.encode("utf-8"))
            return StreamingResponse(byte_stream, media_type="application/json", headers={
                "Content-Disposition": f"attachment; filename={config['Qdrant']['collection_name']}_search_results.json"
            })

        # Otherwise, return as normal JSON response
        return {"status": "ok", "results": out}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get('/get_contacts')
def get_contacts(request:Request):
    """Serve the HTML page for searching contacts."""
    try:
        with open("templates/get_contacts.html", "r") as file:
            html_content = file.read()
        user = request.session.get("user")
        expiry = request.session.get("expiry", 0)
 
        if not user or (expiry and time.time() > expiry):
            request.session.clear()  # clear expired session
            return RedirectResponse(url="/login", status_code=302)

        return HTMLResponse(content=html_content, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))