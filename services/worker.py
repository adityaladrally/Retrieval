import threading
import uuid
import time
from queue import Queue, Empty
from typing import Callable, Any, Dict
import logging

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(self, worker_count: int = 2):
        self.queue: Queue = Queue()
        self.status: Dict[str, Dict[str, Any]] = {}
        self.worker_count = worker_count
        self._start_workers()

    def _start_workers(self):
        for i in range(self.worker_count):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()

    def _worker_loop(self):
        while True:
            try:
                job_id, func, args, kwargs = self.queue.get(timeout=1)
            except Empty:
                time.sleep(0.1)
                continue

            self.status[job_id] = {"state": "running", "progress": 0, "result": None}
            try:
                result = func(*args, **kwargs)
                self.status[job_id]["state"] = "completed"
                self.status[job_id]["result"] = result
                self.status[job_id]["progress"] = 100
            except Exception as e:
                logger.exception('Job %s failed', job_id)
                self.status[job_id]["state"] = "failed"
                self.status[job_id]["result"] = str(e)
            finally:
                self.queue.task_done()

    def enqueue(self, func: Callable, *args, **kwargs) -> str:
        job_id = str(uuid.uuid4())
        self.status[job_id] = {"state": "queued", "progress": 0, "result": None}
        self.queue.put((job_id, func, args, kwargs))
        return job_id

    def get_status(self, job_id: str) -> Dict[str, Any]:
        return self.status.get(job_id, {"state": "unknown"})


# Single global manager that can be imported
manager = JobManager(worker_count=2)
