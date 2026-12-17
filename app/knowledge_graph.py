from app.models import KnowledgeGraph


def validate_knowledge_graph(graph: KnowledgeGraph) -> None:
    entity_ids = [entity.entity_id for entity in graph.entities]
    if len(entity_ids) != len(set(entity_ids)):
        raise ValueError("Duplicate entity IDs found in knowledge graph")

    known_ids = set(entity_ids)
    product_ids = {
        entity.entity_id for entity in graph.entities if entity.entity_type == "product"
    }

    if graph.product_id not in known_ids and not product_ids:
        raise ValueError("Product entity is missing")

    for relation in graph.relationships:
        if relation.source_id not in known_ids:
            raise ValueError(
                f"Unknown source entity: {relation.source_id}"
            )

        if relation.target_id not in known_ids:
            raise ValueError(
                f"Unknown target entity: {relation.target_id}"
            )
