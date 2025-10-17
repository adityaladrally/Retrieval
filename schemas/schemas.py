from pydantic import BaseModel
from typing import Optional, Dict, Any

class Keywords(BaseModel):
    text: str


class SearchRequest(BaseModel):
    query: str
    k:int

class ImportRequest(BaseModel):
    collection_name: str
    tsv_text: str
    delimiter: Optional[str] = None
    batch_size: Optional[int] = 5
