from phase2.schemas.models import FinalMemo, ExtractedClaims, ExtractedClaim, ClaimQuantity
import hashlib

def extract_claims(memo: FinalMemo) -> ExtractedClaims:
    # MOCK EXTRACTION
    return ExtractedClaims(
        loan_id=memo.loan_id,
        condition=memo.condition,
        claims=[
            ExtractedClaim(
                claim_id=f"{memo.condition}_{memo.loan_id}_c001",
                exact_quote="Mock DTI is 34.5%",
                claim_text="Mock DTI is 34.5%",
                claim_type="NUMERICAL",
                quantities=[ClaimQuantity(value=34.5, unit="percent", entity="dti")],
                entities=["dti"],
                source_reference="loan_features.dti"
            )
        ]
    )
