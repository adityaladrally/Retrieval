from fastapi import APIRouter, Form, UploadFile, File, HTTPException, BackgroundTasks
from typing import Optional
import csv, io
import pandas as pd
from utils.get_data_from_cloudsql import run_query_to_df, set_gcp_credentials_from_config, get_connector, connect, stream_query, rows_to_dataframe, close_resources
from services.qdrant_handler import QdrantHandler
from configparser import ConfigParser
import logging
from services.worker import manager
from typing import Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

config = ConfigParser()
config.read('config/config.ini')

router = APIRouter()
qdrant = QdrantHandler(embedding_model='BAAI/bge-base-en-v1.5', embedding_type='fastembed')
@router.post('/import_contacts')
async def import_contacts(
    background_tasks: BackgroundTasks,
    background: Optional[bool] = Form(False),
    batch_size: Optional[int] = Form(1000),  # Increased default for better performance with large datasets
):
    """Import CSV/TSV contact data from uploaded file, convert to pandas DataFrame and upsert into Qdrant collection."""
    try:
        collection_name = config['Qdrant']['collection_name']
        if not qdrant.is_collection(collection_name):
            qdrant.create_collection(collection_name)
        logger.info('import_contacts called for collection=%s batch_size=%s', collection_name, batch_size)
        
        set_gcp_credentials_from_config()
        instance_connection_name = config['Database']['cloudsql_instance']
        database_name = config['Database']['db_name']
        user = config['Database']['db_user']
        password = config['Database']['db_password']

        connector = get_connector()
        conn = None
        try:
            conn = connect(connector, instance_connection_name, database_name, user, password)

            try:
                last_index = qdrant.get_last_index(collection_name)
            except Exception:
                last_index = 0
            next_id = int(last_index) + 1

            chunk_index = 0
            result = None  # Track the last result for non-background mode
            total_processed = 0
            
            for rows, columns in stream_query(conn, "SELECT * FROM media_contact_00001;", chunk_size=batch_size):
                chunk_index += 1
                df_chunk = rows_to_dataframe(rows, columns)
                total_processed += len(df_chunk.index)
                logger.info('Processing chunk %d: %d rows (total: %d)', chunk_index, len(df_chunk.index), total_processed)

                content = [f"\nIndustry Focus: {r.get('Industry','')} \n Title: {r.get('Title','')} \n Tags: {r.get('Tags','')} " for r in df_chunk.to_dict(orient='records')]
                cols = df_chunk.columns.tolist()
                metadata_cols = [c for c in cols if c not in ['Industry', 'Tags']]
                try:
                    metadatas = [{k: v for k, v in r.items() if k in metadata_cols} for r in df_chunk.to_dict(orient='records')]
                except Exception as e:
                    logger.exception('Failed to build metadatas from dataframe chunk')
                    raise e

                ids = list(range(next_id, next_id + len(content)))
                next_id += len(content)

                if background:
                    import uuid
                    job_id = str(uuid.uuid4())
                    manager.status[job_id] = {"state": "queued", "progress": 0, "result": None}
                    
                    def _bg_wrapper(job_id, local_content, local_ids, local_metadatas, collection_name, batch_size):
                        manager.status[job_id]["state"] = "running"
                        try:
                            res = qdrant.upsert_to_collection(
                                collection_name=collection_name,
                                content=local_content,
                                ids=local_ids,
                                metadatas=local_metadatas,
                                batch_size=batch_size,
                                skip_existing=True,
                            )
                            manager.status[job_id]["state"] = "completed"
                            manager.status[job_id]["result"] = res
                            manager.status[job_id]["progress"] = 100
                        except Exception as e:
                            logger.exception('Background job %s failed', job_id)
                            manager.status[job_id]["state"] = "failed"
                            manager.status[job_id]["result"] = str(e)

                    background_tasks.add_task(_bg_wrapper, job_id, content, ids, metadatas, collection_name, batch_size)
                    logger.info('Scheduled background import job %s for chunk %d', job_id, chunk_index)
                else:
                    result = qdrant.upsert_to_collection(
                        collection_name=collection_name,
                        content=content,
                        ids=ids,
                        metadatas=metadatas,
                        batch_size=batch_size,
                        skip_existing=True,
                    )
                    logger.info('Chunk %d upsert result: %s', chunk_index, result)

        finally:
            close_resources(conn, connector)

        if background:
            return {"status": "queued", "message": f"Processing {total_processed} records in background"}
        return {"status": "ok", "total_processed": total_processed, "chunks": chunk_index, "result": result}
        
    except Exception as e:
        logger.exception('import_contacts failed')
        raise e


@router.get('/import_status/{job_id}')
def import_status(job_id: str):
    status = manager.get_status(job_id)
    return status