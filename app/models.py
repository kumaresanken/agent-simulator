from pydantic import BaseModel, Field
from typing import TypedDict, Literal, Optional

class Product(BaseModel):
    name: str
    price: float
    description: str

class SimulationState(TypedDict):
    product_info: str
    initial_reviews: dict[str, str]
    current_reviews: dict[str, str]
    final_report: dict[str, str]
    round_number: int
    max_rounds: int

# Knowledge graph models

class ReviewInput(BaseModel):
    review_id: str
    rating: Optional[float] = None
    text: str


class KnowledgeInput(BaseModel):
    product_id: str
    name: str
    price: float
    description: str
    reviews: list[ReviewInput]


class Entity(BaseModel):
    entity_id: str
    entity_type: Literal[
        "product",
        "feature",
        "review",
        "claim",
        "customer_need",
        "issue",
    ]
    name: str

# Relationship model represents a directed relationship between two entities in the knowledge graph.
class Relationship(BaseModel):
    source_id: str
    relation: Literal[
        "has_feature",
        "mentions",
        "supports",
        "contradicts",
        "affects",
        "indicates_need",
    ]
    target_id: str
    evidence: str
    source_review_id: Optional[str] = None
    confidence: float = Field(ge=0, le=1)


# KnowledgeGraph model represents a knowledge graph for a product, consisting of a product ID, a list of entities,
class KnowledgeGraph(BaseModel):
    product_id: str
    entities: list[Entity]
    relationships: list[Relationship]