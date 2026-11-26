import concurrent.futures
import time
from typing import List, Callable, Any
from tqdm import tqdm
from ..models.base import BaseModel, ModelResponse
from ..dataset.mmlu_loader import MMLUQuestion


class BatchWorker:
    """
    Executes large-scale batch model completions with concurrency,
    progress monitoring, and batch checkpointing.
    """

    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers

    def execute_batch(
        self,
        tasks: List[tuple],  # (model, question, temperature, run_id)
        desc: str = "Generating Completions"
    ) -> List[ModelResponse]:
        results = []

        def worker_fn(args):
            model: BaseModel
            question: MMLUQuestion
            temp: float
            run_id: int
            model, question, temp, run_id = args
            return model.generate(question, temperature=temp, run_id=run_id)

        with tqdm(total=len(tasks), desc=desc, dynamic_ncols=True) as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = [executor.submit(worker_fn, task) for task in tasks]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        res = future.result()
                        results.append(res)
                    except Exception as e:
                        print(f"Worker task error: {e}")
                    pbar.update(1)

        return results
