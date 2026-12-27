
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction: dict[str, float] = Field(
        ...,
        description="Raw credit card transaction features"
    )
