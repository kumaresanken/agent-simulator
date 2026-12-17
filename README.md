# AI Product Review Simulator

A local FastAPI service that uses Ollama-hosted language models to simulate product reviews from multiple customer perspectives. It can also review a product-page image and extract a product knowledge graph from supplied product and review data.

## Features

- **Multi-agent product reviews:** Budget-conscious and family-shopping personas independently evaluate a product, then can reconsider their reviews after seeing other agents' feedback.
- **Final synthesis:** A neutral analyst returns a JSON report covering the summary, areas of agreement and disagreement, strengths, risks, missing evidence, and recommendation.
- **Product-page image review:** Two configured shopper personas assess an uploaded image against page-quality and purchase-confidence criteria.
- **Knowledge graph generation:** Generates product, feature, review, claim, customer-need, and issue entities with evidence-backed relationships.
- **Interactive API docs:** FastAPI serves Swagger UI at `/docs` while the service is running.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running locally
- Enough memory to run the selected models; the vision model may require additional resources

The current model settings are in `app/config.py`:

- `qwen3.5:9b` for text review, synthesis, and knowledge-graph generation
- `qwen3-vl:8b` for product-page image analysis

Download the models before making API requests. Model tags may vary by Ollama release; check the model library if a configured tag is unavailable.

## Setup

From the project directory:

1. Create and activate a virtual environment:

	 ```sh
	 python3 -m venv .venv
	 source .venv/bin/activate
	 ```

2. Install the Python dependencies:

	 ```sh
	 python -m pip install --upgrade pip
	 pip install -r requirements.txt
	 ```

3. Ensure Ollama is running, then download the configured models:

	 ```sh
	 ollama pull qwen3.5:9b
	 ollama pull qwen3-vl:8b
	 ```

	 If Ollama is not already running as a background service, start it in a separate terminal with `ollama serve`.

4. Start the API from the project directory:

	 ```sh
	 python main.py
	 ```

	 The development server starts at `http://127.0.0.1:8000` and reloads when application files change. Alternatively, run `uvicorn app.main:app --reload`.

5. Open `http://127.0.0.1:8000/docs` to explore and call the API interactively. The health endpoint is `http://127.0.0.1:8000/`.

## API examples

### Analyze a product

`max_rounds` is a query parameter. A value of `0` runs the independent reviews and final synthesis without peer discussion. Higher values allow additional discussion rounds, including the initial review in the round count.

```sh
curl -X POST 'http://127.0.0.1:8000/analyse?max_rounds=2' \
	-H 'Content-Type: application/json' \
	-d '{
		"name": "Demo headphones",
		"price": 4999,
		"description": "Wireless over-ear headphones with active noise cancellation and USB-C charging."
	}'
```

The response contains the submitted product, `initial_reviews`, `final_reviews`, and a synthesized `final_report`.

### Analyze a product-page image

Send an image as multipart form data under the field name `file`:

```sh
curl -X POST 'http://127.0.0.1:8000/analyse-image' \
	-F 'file=@./product-page.png;type=image/png'
```

The response contains persona-specific structured reviews. Only information visible in the uploaded image is assessed.

### Generate a product knowledge graph

```sh
curl -X POST 'http://127.0.0.1:8000/knowledge-graph' \
	-H 'Content-Type: application/json' \
	-d '{
		"product_id": "headphones-001",
		"name": "Demo headphones",
		"price": 4999,
		"description": "Wireless headphones with active noise cancellation.",
		"reviews": [
			{
				"review_id": "review-001",
				"rating": 4,
				"text": "Noise cancellation works well, but the ear cups feel warm."
			}
		]
	}'
```

`/extract-knowledge` is currently a placeholder and returns an empty response.

## Run tests

With the virtual environment activated, run:

```sh
python -m unittest discover -s tests -v
```

The image endpoint test mocks the Ollama-backed analysis call, so tests do not require the vision model to be downloaded. Tests for workflows that call Ollama directly may require a running Ollama service and the configured model.

## Project layout

```text
.
├── main.py                    # Starts the FastAPI development server
├── requirements.txt           # Python dependencies
├── app/
│   ├── main.py                # API routes
│   ├── config.py              # Model names and text-review personas
│   ├── agents.py              # Ollama-backed agent calls
│   ├── simulator.py           # Review rounds and final synthesis
│   ├── graph.py               # LangGraph workflow
│   ├── models.py              # Request and state models
│   ├── k_simulator.py         # Knowledge-graph generation
│   └── knowledge_graph.py     # Knowledge-graph validation helpers
├── personaAgent/
│   └── image_simulator.py     # Image review personas and scoring
├── tests/
│   └── test_simulator.py      # API and simulation tests
└── output/                    # Example/generated response data
```

## Notes

- The service expects Ollama to be accessible locally and currently has no authentication configured. Do not expose it to an untrusted network as-is.
- The `FAST_MODEL_NAME` setting exists in configuration, but the current text-agent implementation sends requests to `MODEL_NAME`; the active text model is therefore `qwen3.5:9b`.
- Reviews and recommendations are simulated opinions based on the input provided. They are not verified product facts.
