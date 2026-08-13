import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from phase2.src.extraction.extractor import extract_claims
from phase2.schemas.models import FinalMemo
from phase2.src.logging.lineage import append_jsonl

def main():
    memos_path = 'phase2/artifacts/final_memos.jsonl'
    claims_path = 'phase2/artifacts/extracted_claims.jsonl'
    
    if not os.path.exists(memos_path):
        return
        
    with open(memos_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            memo = FinalMemo(**data)
            claims = extract_claims(memo)
            append_jsonl(claims_path, claims.model_dump())

if __name__ == "__main__":
    main()
