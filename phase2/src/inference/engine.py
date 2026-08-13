from typing import Dict, Any
from phase2.schemas.models import FinalMemo, FailureRecord
import time
import hashlib

class InferenceEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.backend = config['inference']['backend']
        if self.backend != "mock":
            raise RuntimeError("EXPLICIT MOCK-ONLY LOCK: Real vLLM inference cannot run without authorization flag.")

    def generate(self, prompt: str) -> Dict[str, Any]:
        start = time.time()
        
        # Mock logic
        text = f"MOCK OUTPUT FOR: {hashlib.sha256(prompt.encode()).hexdigest()[:8]}"
        
        latency = int((time.time() - start) * 1000)
        return {
            "text": text,
            "tokens": 50,
            "latency_ms": latency
        }
