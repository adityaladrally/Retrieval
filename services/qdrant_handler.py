import re
from typing import Union, Tuple, List, Any, Dict, Optional
from abc import ABC, abstractmethod
import fastembed
from qdrant_client import QdrantClient, models
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
import logging

# Module logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseEmbedder(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for given text"""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get dimension of embeddings"""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get name of the model"""
        pass
class SparseEmbedder(BaseEmbedder):
    """Wrapper for sparse embedding models"""
    
    def __init__(self):
        model_name = 'prithivida/Splade_PP_en_v1'
        self._embedder = fastembed.SparseTextEmbedding(model_name=model_name)
        self._model_name = model_name
        
    
    def embed(self, text: str):
        """Generate sparse embedding using fastembed"""
        return list(self._embedder.embed(text))
    
    @property
    def dimension(self) -> int:
        return self.dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name

class ColbertEmbedder(BaseEmbedder):
    """Wrapper for ColBERT embedding models"""
    
    def __init__(self):
        self._embedder = models.LateInteractionTextEmbedding(model_name="colbert-ir/colbertv2.0")
        self._model_name = "colbert-ir/colbertv2.0"
        self._dimension = self._embedder.embedding_size
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding using ColBERT"""
        return self._embedder.embed(text, normalize_embeddings=True)
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name

class FastEmbedEmbedder(BaseEmbedder):
    """Wrapper for fastembed embedding models"""
    
    def __init__(self, model_name: str):
        self._embedder = fastembed.TextEmbedding(model_name=model_name)
        self._model_name = model_name
        self._dimension = self._embedder._get_model_description(model_name).dim
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding using fastembed"""
        return list(self._embedder.embed(text))[0]
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name

class SentenceTransformerEmbedder(BaseEmbedder):
    """Wrapper for sentence-transformers embedding models"""
    
    def __init__(self, model_name: str):
        
        self._embedder = SentenceTransformer(model_name, device='cpu')
        self._model_name = model_name
        self._dimension = self._embedder.get_sentence_embedding_dimension()
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding using sentence-transformers"""
        return self._embedder.encode(text, normalize_embeddings=True).tolist()
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name

class QdrantHandler:
    _instance = None

    QDRANT_CLIENT = 'https://qdrant-service-472419903197.us-east5.run.app'
    EMBEDDING_MODELS = {
        'fastembed': {
            'FAST_BGE_BASE': 'BAAI/bge-base-en-v1.5',
            'BGE_BASE': 'BAAI/bge-base-en-v1.5'
        },
        'sentence-transformers': {
            'DEFAULT_ST': 'all-MiniLM-L6-v2'  # Example default model
        }
    }
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, embedding_model: Optional[str] = None, embedding_type: str = 'fastembed'):
        """
        Initialize QdrantHandler with optional embedding model configuration
        
        Args:
            embedding_model: Name of the embedding model to use
            embedding_type: Type of embedding ('fastembed' or 'sentence-transformers')
        """
        try:
            self.qdrant = QdrantClient(self.QDRANT_CLIENT,api_key=None,prefer_grpc=False, timeout=60, port=None,https=True)
            
            # Initialize embedder based on configuration
            self._initialize_embedder(embedding_model, embedding_type)
            
            # Initialize vector parameters
            self.vector_params = {
                self.embedder.model_name: models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE
                ),
                "colbert-ir/colbertv2.0": models.VectorParams(
                distance=models.Distance.COSINE,
                size=128,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
            }
            self.sparse_vectors_config = {
            "prithivida/Splade_PP_en_v1": models.SparseVectorParams(
                index=models.SparseIndexParams(
                    on_disk=False,
                )
            )}
    
        except Exception as e:
            error_message = f"An error occurred while initializing QdrantHandler: {e}"
            logger.exception(error_message)
            raise e

    def _initialize_embedder(self, model_name: Optional[str], embedding_type: str):
        """Initialize the appropriate embedder based on configuration"""
        self.sparse_embedder = SparseEmbedder()
        self.colbert_embedder = ColbertEmbedder()
        if embedding_type == 'fastembed':
            model_name = model_name or self.EMBEDDING_MODELS['fastembed']['BGE_BASE']
            self.embedder = FastEmbedEmbedder(model_name)
        elif embedding_type == 'sentence-transformers':
            model_name = model_name or self.EMBEDDING_MODELS['sentence-transformers']['DEFAULT_ST']
            self.embedder = SentenceTransformerEmbedder(model_name)
        else:
            raise ValueError(f"Unsupported embedding type: {embedding_type}")
        
        

    # Rest of the methods remain largely the same, but with embedding-related calls updated to use self.embedder
    
    def create_collection(self, collection_name: str) -> bool:
        """Create a collection with the configured vector parameters"""
        try:
            collection_list = (c.name for c in self.qdrant.get_collections().collections)
            if collection_name in collection_list:
                logger.info('Collection Already Exists!')
                return True
                
            result = self.qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=self.vector_params,
                sparse_vectors_config=self.sparse_vectors_config,
                shard_number=1

            )

            if not result:
                return False

            logger.info(f'Successfully created collection: {collection_name}')
            return result

        except Exception as e:
            if 'already exists' in str(e):
                logger.info('Collection already exists')
            else:
                error_message = f"An error occurred while creating collection for collection named: {collection_name}, error:{e}"
                logger.exception(error_message)
                raise e

    def custom_chunker(self, data: List[any], chunk_size: int):
        """Create chunks for batch processing"""
        for i in range(0, len(data), chunk_size):
            yield data[i:i + chunk_size]

    def remove_non_word_characters(self, text: str) -> str:
        """Clean text while preserving email addresses"""
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(email_pattern, text)
        
        cleaned_text = re.sub(r'[^a-zA-Z0-9@ ]+', ' ', text)
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
        cleaned_emails = [re.sub(r'[^a-zA-Z0-9@ ]+', ' ', email) for email in emails]
        cleaned_emails = [re.sub(r'\s+', ' ', email) for email in cleaned_emails]
        
        for email, cleaned_email in zip(emails, cleaned_emails):
            cleaned_text = cleaned_text.replace(cleaned_email, email)

        return cleaned_text.strip()

    def is_payload_exists(self, collection_name: str, payload: Dict) -> bool:
        """Check if a payload exists in the Qdrant collection"""
        response, _ = self.qdrant.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="id", match=MatchValue(value=payload["id"])),
                ]
            ),
            limit=1
        )
        return bool(response)
    
    def check_if_id_exists(self, collection_name: str, id: Any) -> bool:
        """Check if a point with the given ID exists in the collection"""
        response, _ = self.qdrant.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="id", match=MatchValue(value=id)),
                ]
            ),
            limit=1
        )
        return bool(response)
    def upsert_to_collection(self, collection_name: str, content: List[str], ids: List[int], 
                            metadatas: List[dict], batch_size: int = 5, retry_attempts: int = 3,
                            skip_existing: bool = True) -> dict:
        """Upsert documents to collection with embeddings"""
        results = {
            'successful_batches': 0,
            'failed_batches': 0,
            'inserted_records': 0,
            'skip_records': 0
        }

        # Validate input lengths
        if len(content) != len(ids) or len(content) != len(metadatas):
            raise ValueError("Content, ids, and metadatas must have the same length")

        total_records = len(content)
        total_batches = (total_records + batch_size - 1) // batch_size

        logger.info("Starting upsert process: %d records in %d batches", total_records, total_batches)

        try:
            for batch_num, (content_batch, ids_batch, metadatas_batch) in enumerate(
                zip(
                    self.custom_chunker(content, batch_size),
                    self.custom_chunker(ids, batch_size),
                    self.custom_chunker(metadatas, batch_size)
                ), start=1
            ):
                success = False
                attempt = 0

                while not success and attempt < retry_attempts:
                    try:
                        attempt += 1
                        logger.info("Processing batch %d/%d, attempt %d", batch_num, total_batches, attempt)
                        logger.info("Batch contains %d records", len(content_batch))


                        # Prepare filtered batches to avoid modifying lists while iterating
                        filtered_contents: List[str] = []
                        filtered_ids: List[int] = []
                        filtered_metadatas: List[dict] = []

                        # If skip_existing is enabled, do a bulk retrieve for ids in this batch
                        existing_ids = set()
                        if skip_existing:
                            try:
                                candidate_ids = [
                                    (metadatas_batch[idx].get('id') if isinstance(metadatas_batch[idx], dict) and metadatas_batch[idx].get('id') is not None else ids_batch[idx])
                                    for idx in range(len(content_batch))
                                    if idx < len(ids_batch)
                                ]
                                # Filter out None
                                candidate_ids = [cid for cid in candidate_ids if cid is not None]
                                if candidate_ids:
                                    retrieved = self.qdrant.retrieve(collection_name=collection_name, ids=candidate_ids)
                                    # retrieved is a list of records (or None for missing). Collect present ids
                                    for rec in retrieved:
                                        if rec is not None and hasattr(rec, 'id'):
                                            existing_ids.add(rec.id)
                            except Exception:
                                # Fallback: If bulk retrieve fails, keep existing_ids empty so we fall back to per-id checks
                                existing_ids = set()

                        for idx, item in enumerate(content_batch):
                            # determine candidate id for existence check
                            meta_id = None
                            if idx < len(metadatas_batch) and isinstance(metadatas_batch[idx], dict):
                                meta_id = metadatas_batch[idx].get('id')
                            point_id = meta_id if meta_id is not None else (ids_batch[idx] if idx < len(ids_batch) else None)

                            if point_id is not None:
                                if skip_existing and point_id in existing_ids:
                                    results['skip_records'] += 1
                                    continue
                                # fallback per-id check if skip_existing disabled or bulk retrieve empty
                                if not skip_existing and self.check_if_id_exists(collection_name=collection_name, id=point_id):
                                    results['skip_records'] += 1
                                    continue

                            filtered_contents.append(item)
                            filtered_ids.append(ids_batch[idx] if idx < len(ids_batch) else None)
                            filtered_metadatas.append(metadatas_batch[idx] if idx < len(metadatas_batch) else {})

                        # Replace with filtered lists
                        content_batch = filtered_contents
                        ids_batch = filtered_ids
                        metadatas_batch = filtered_metadatas

                        # Generate embeddings
                        embeddings = [self.embedder.embed(str(d)) for d in content_batch]
                        sparse_embeddings = [list(self.sparse_embedder.embed(str(d))) for d in content_batch]
                        colbert_embeddings = [list(self.colbert_embedder.embed(str(d)))[0] for d in content_batch]

                        points: List[models.PointStruct] = []
                        for id_val, content_item, metadata, embedding, sparse, colbert in zip(ids_batch, content_batch, metadatas_batch, embeddings, sparse_embeddings, colbert_embeddings):
                            payload = {'document': content_item}
                            payload.update(metadata)
                            logger.debug("payload=%s", payload)

                            points.append(
                                models.PointStruct(
                                    id=id_val,
                                    payload=payload,
                                    vector={
                                        self.embedder.model_name: embedding,
                                        "colbert-ir/colbertv2.0": colbert,
                                        self.sparse_embedder.model_name: models.SparseVector(indices=sparse[0].indices.tolist(), values=sparse[0].values.tolist())
                                    }
                                )
                            )
                            results['inserted_records'] += 1

                        logger.info("Batch %d: %d new points to insert, %d skipped", batch_num, len(points), (len(filtered_contents) - len(points)))

                        if points:
                            result = self.qdrant.upsert(collection_name=collection_name, wait=True, points=points)
                            if str(result.status) == 'completed':
                                logger.info('Batch %d successfully updated to qdrant with %d points.', batch_num, len(points))
                                results['successful_batches'] += 1
                                success = True
                            else:
                                raise Exception(f'Batch {batch_num} failed: result status {result.status}')
                        else:
                            logger.info('Batch %d: No new points to insert, all records already exist', batch_num)
                            results['successful_batches'] += 1
                            success = True

                    except Exception as e:
                        logger.exception('Error in batch %d, attempt %d: %s', batch_num, attempt, e)
                        if attempt >= retry_attempts:
                            logger.error('Failed to update batch %d after %d attempts.', batch_num, retry_attempts)
                            results['failed_batches'] += 1
                            success = True

                progress = (batch_num / total_batches) * 100
                logger.info("Progress: %.2f%% completed", progress)

            logger.info('Update finished: %d successful batches, %d failed batches, %d records inserted, %d records skipped',
                        results['successful_batches'], results['failed_batches'], results['inserted_records'], results['skip_records'])
            return results

        except Exception as e:
            error_message = f"An error occurred during the collection update process for collection {collection_name}: {e}"
            logger.exception(error_message)
            raise e

    def delete_via_id(self, collection_name: str, ids: List[int]) -> bool:
        """Delete points by their IDs"""
        try:
            if not ids:
                logger.error('The id list cannot be Empty!')
                raise ValueError('The id list cannot be Empty!')
                
            result = self.qdrant.delete(
                collection_name=collection_name,
                points_selector=models.PointIdsList(points=ids)
            )

            if str(result.status) == 'completed':
                logger.info('Successfully deleted data points via id to qdrant for collection name: %s', collection_name)
                return True
            else:
                logger.error('A failure occurred while deleting data points via id to qdrant for collection name: %s', collection_name)
                return False
        except Exception as e:
            error_message = f"An error occurred while deleting data points via id to collection for collection named: {collection_name}, error:{e}"
            logger.exception(error_message)
            raise e

    def delete_via_metadata(self, collection_name: str, key: str, value: str) -> bool:
        """Delete points matching metadata key-value pair"""
        try:
            result = self.qdrant.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key=key,
                                match=models.MatchValue(value=value)
                            )
                        ]
                    )
                )
            )
            return str(result.status) == 'completed'
        except Exception as e:
            error_message = f"An error occurred while deleting via metadata to collection for collection named: {collection_name}, error:{e}"
            logger.exception(error_message)
            raise e

    def get_chunks_with_similarity_score(self, collection_name: str, text: str, k: int = 4, **kwargs) -> List[models.ScoredPoint]:
        """Perform similarity search and return top k results"""
        try:
            
            # Preprocess query text
            if text[-1] in ['?', '!', '.', '']:
                changed_text = text[:len(text) - 1]
            else:
                changed_text = text

            text_list = changed_text.split()
            substrings = []
            
            # Create substrings for filtering
            for i in range(1, min(6, len(text_list)) + 1):
                for j in range(len(text_list)):
                    if j + i > len(text_list):
                        continue
                    substrings.append(' '.join(text_list[j:j + i]))
                    
            strings = []
            for s in substrings:
                strings.append(s.lower())
                strings.append(s.upper())
                strings.append(s.title())

            # Generate query embedding (dense) and sparse embedding using the configured embedders
            query_embedding = self.embedder.embed(text)
            sparse_embedding = self.sparse_embedder.embed(text)
            colbert_embedding = list(self.colbert_embedder.embed(text))
            colbert_embedding = colbert_embedding[0]
            
            # Use Prefetch with the dense and sparse embeddings. Use the sparse embedder's model name
            # (don't reference attributes on the QdrantClient instance directly)
            chunks = self.qdrant.query_points(
                collection_name=collection_name,
                prefetch =[
                            models.Prefetch(
                                using = self.embedder.model_name,
                                query = query_embedding,
                                limit = 100000
                            ),
                            models.Prefetch(
                                using = self.sparse_embedder.model_name,
                                query = models.SparseVector(indices=sparse_embedding[0].indices, values=sparse_embedding[0].values),
                                limit = 100000
                            ),
                        ],
                       
                        

                
                    query=colbert_embedding,
                    using="colbert-ir/colbertv2.0",
                    limit=k
                )
            
            
                

            
          
            logger.info("Number of points retrieved: %d", len(chunks.points))
           
            scores = [chunk.score/colbert_embedding.shape[0] for chunk in chunks.points]
            for i in range(len(chunks.points)):
                chunks.points[i].score = scores[i]

            



            # print(f'Scores: {scores}')
            logger.info('Successfully fetched data from qdrant')
            return chunks.points
        except Exception as e:
            error_message = f"An error occurred while getting chunks with similarity score to collection for collection named: {collection_name}, error:{e}"
            logger.exception(error_message)
            raise e

    def get_all_data(self, collection_name: str) -> List[models.Record] | List:
        """Get all points from a collection"""
        if not self.count_points(collection_name=collection_name):
            return []

        data = self.qdrant.scroll(
            collection_name=collection_name,
            limit=self.count_points(collection_name=collection_name)
        )
        return data[0]

    def get_points_by_id(self, collection_name: str, text: str = None, 
                        ids: List[int] = []) -> Union[List[models.QueryResponse], Tuple[List[models.Record]]]:
        """Retrieve points by their IDs, optionally with similarity search"""
        if not ids:
            raise ValueError('The id list cannot be empty')

        if text is not None:
            query_embedding = self.embedder.embed(text)
            search_result = self.qdrant.search(
                collection_name=collection_name,
                query_vector=(self.embedder.model_name, query_embedding),
                query_filter=models.Filter(
                    should=[models.HasIdCondition(has_id=ids)]
                ),
            )
        else:
            search_result = self.qdrant.retrieve(
                collection_name=collection_name,
                ids=ids
            )

        return search_result

    def count_points(self, collection_name: str) -> int:
        """Count points in a collection"""
        points = self.qdrant.count(collection_name=collection_name)
        return points.count

    def get_last_index(self, collection_name: str) -> int:
        """Get the highest ID in a collection"""
        if self.is_collection(collection_name):
            points = self.get_all_data(collection_name=collection_name)
            if points:
                ids = [record.id for record in points]
                return ids[-1]
        return 0

    def response_similarity(self, collection_name: str, text: str, 
                            chunk_ids: List[int]) -> dict[str, float | Any]:
        """Calculate similarity between text and retrieved chunks"""
        query_embedding = self.embedder.embed(text)
        
        chunks = self.qdrant.search(
            collection_name=collection_name,
            query_vector=(self.embedder.model_name, query_embedding),
            query_filter=models.Filter(
                should=[models.HasIdCondition(has_id=chunk_ids)]
            ),
            limit=4
        )
        
        result = [{
            'chunk': chunk.payload['document'], 
            'score': chunk.score, 
            'url': chunk.payload.get('url', '')
        } for chunk in chunks]
        
        return result[0] if result else {}

    def get_similar_questions(self, collection_name: str, text: str, 
                                k: int = 4) -> List[models.QueryResponse]:
        """Find similar questions to the given text"""
        query_embedding = self.embedder.embed(text)
        
        chunks = self.qdrant.search(
            collection_name=collection_name,
            query_vector=(self.embedder.model_name, query_embedding),
            limit=k,
        )
        return chunks

    def is_collection(self, collection_name: str) -> bool:
        """Check if a collection exists"""
        try:
            collection_list = (c.name for c in self.qdrant.get_collections().collections)
            logger.debug("collection_list: %s", collection_list)
            return collection_name in collection_list
        except Exception as e:
            logger.exception("Error checking collection existence: %s", e)
            return False

   
if __name__ == "__main__":
    logger.info("Testing QdrantHandler...")
    qdrant_handler = QdrantHandler(embedding_model='BAAI/bge-base-en-v1.5', embedding_type='fastembed')
    logger.info("QdrantHandler initialized.")
    collection_name = "test_collection"
    qdrant_handler.create_collection(collection_name)
    logger.info('Collection created: %s', qdrant_handler.is_collection(collection_name))