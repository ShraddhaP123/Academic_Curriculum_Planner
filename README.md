# Academic Curriculum Planner — Graph RAG (Course → Skill → Career)

This is a **Graph-RAG** demo:
- Graph retrieval happens over a curriculum knowledge graph (**courses, prerequisites, skills, careers**).
- An open-source **Hugging Face LLM** produces a grounded explanation **only from retrieved evidence**.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use with your notebook output
Export the graph to GraphML in your notebook:
```python
import networkx as nx
nx.write_graphml(G, "curriculum_graph.graphml")
```

Place `curriculum_graph.graphml` in the same folder as `app.py`, then run the app.

## Hugging Face model
Default model:
- `Qwen/Qwen2.5-3B-Instruct`

Override with:
```bash
export HF_MODEL=Qwen/Qwen2.5-3B-Instruct
```

If GPU + bitsandbytes are available, the app attempts 4-bit quantization automatically.
