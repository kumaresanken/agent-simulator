import logging
import time

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import APP_TITLE
from app.models import Product, KnowledgeInput
from app.simulator import run_product_simulation
from app.k_simulator import build_knowledge_graph
from app.graph import builder
from personaAgent.image_simulator import analyze_all_personas

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title=APP_TITLE)

# compile the lang graph
simulation_graph = builder.compile()

@app.get("/")
def home():
    return {"message": "Multi-agent simulator is running!"}


@app.post("/analyse")
def analyze_product(product: Product, max_rounds: int = 0):
    print(f"Received product for analysis: {product.name}, max_rounds={max_rounds}")
    product_info = (
        f"Product: {product.name}\n"
        f"Price: ₹{product.price}\n"
        f"Description: {product.description}"
    )
    try:
        start = time.perf_counter()
        logger.info("Starting product analysis: %s | max_rounds=%s", product.name, max_rounds)
        result = simulation_graph.invoke({
            "product_info": product_info,
            "initial_reviews": {},
            "current_reviews": {},
            "final_report": {},
            "round_number": 0,
            "max_rounds": max_rounds,
        })
        elapsed = time.perf_counter() - start
        logger.info("Product analysis finished in %.2f seconds for %s", elapsed, product.name)

        return {
            "product": product.model_dump(),
            "initial_reviews": result["initial_reviews"],
            "final_reviews": result["current_reviews"],
            "final_report": result["final_report"],
        }
        
        # V2.0 simulation function
        #return run_product_simulation(product)

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Simulation failed: {error}",
        ) from error

@app.post("/extract-knowledge")
def extract_knowledge(data: KnowledgeInput):
    return ''

@app.post("/knowledge-graph")
def knowledge_graph(data: KnowledgeInput):
    # Return the knowledge graph structure as a dictionary
    # Prepare the source data for Qwen
    knowledge_graph = build_knowledge_graph(data)

    return knowledge_graph

@app.post("/analyse-image")
async def analyze_image(file: UploadFile = File(...)):
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    return await analyze_all_personas(image_bytes)