import os
import asyncio
import aiohttp
import time
import logging
from typing import List, Dict, Optional
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

class LLMRouter:
    def __init__(self):
        self.backend = os.getenv("LLM_BACKEND", "vllm")  # 'vllm' or 'groq'
        self.vllm_url = os.getenv("VLLM_URL", "http://localhost:8000/v1")
        self.vllm_model = os.getenv("VLLM_MODEL", "mistral-7b-instruct-v0.2")
        
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.timeout = 30  # seconds for vLLM before fallback

        # Initialize Groq client
        self.groq_client = None
        if self.groq_api_key:
            self.groq_client = ChatGroq(
                groq_api_key=self.groq_api_key,
                model_name=self.groq_model
            )

    async def _call_vllm(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> Dict:
        start_time = time.perf_counter()
        
        payload = {
            "model": self.vllm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        headers = {"Content-Type": "application/json"}
        
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(
                    f"{self.vllm_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    response.raise_for_status()
                    data = await response.json()
                    
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    return {
                        "text": data["choices"][0]["message"]["content"],
                        "backend_used": "vllm",
                        "latency_ms": latency_ms,
                        "tokens_used": data.get("usage", {}).get("total_tokens", 0)
                    }
            except Exception as e:
                logger.warning(f"vLLM unavailable, fell back to Groq: {e}")
                raise

    async def _call_groq(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> Dict:
        if not self.groq_client:
            raise ValueError("Groq API key not provided for fallback.")
            
        start_time = time.perf_counter()
        
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        lc_messages = []
        for msg in messages:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            elif msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                lc_messages.append(AIMessage(content=msg["content"]))
                
        self.groq_client.temperature = temperature
        self.groq_client.max_tokens = max_tokens

        # Call synchronously in thread pool
        response = await asyncio.to_thread(self.groq_client.invoke, lc_messages)
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        tokens_used = 0
        if hasattr(response, "response_metadata"):
            tokens_used = response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
            
        return {
            "text": response.content,
            "backend_used": "groq",
            "latency_ms": latency_ms,
            "tokens_used": tokens_used
        }

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None
    ) -> Dict:
        """
        Returns: {
            "text": str,
            "backend_used": str,
            "latency_ms": float,
            "tokens_used": int
        }
        """
        prompt_length = sum(len(m.get("content", "")) for m in messages)
        if system_prompt:
            prompt_length += len(system_prompt)
            messages = [{"role": "system", "content": system_prompt}] + messages

        result = None
        
        if self.backend != "groq":
            try:
                result = await self._call_vllm(messages, temperature, max_tokens)
            except Exception:
                # Fallback on any error
                result = await self._call_groq(messages, temperature, max_tokens)
        else:
            result = await self._call_groq(messages, temperature, max_tokens)
            
        # Logging
        logger.info(
            f"LLMRouter request | Backend: {result['backend_used']} | "
            f"Latency: {result['latency_ms']:.2f}ms | Tokens: {result['tokens_used']} | "
            f"Prompt chars: {prompt_length}"
        )
        
        return result
