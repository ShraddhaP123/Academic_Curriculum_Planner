import os
import json
from typing import Dict, List, Tuple, Any

import streamlit as st
import networkx as nx

# ---------------------------
# Optional: Hugging Face LLM
# ---------------------------
HF_MODEL_DEFAULT = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-3B-Instruct")

def _try_load_llm():
    """
    Loads a small open-source HF model for local/Colab inference.
    Uses transformers + bitsandbytes 4-bit if available.
    Falls back gracefully if GPU/bnb not available.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        model_id = HF_MODEL_DEFAULT

        # Prefer GPU if available
        device_map = "auto" if torch.cuda.is_available() else None

        # Try 4-bit quant on GPU if bitsandbytes available
        quant_kwargs = {}
        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                quant_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                device_map = "auto"
            except Exception:
                pass

        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=(torch.float16 if torch.cuda.is_available() else None),
            **quant_kwargs
        )

        gen = pipeline(
            "text-generation",
            model=model,
            tokenizer=tok,
            max_new_tokens=350,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
        )
        return gen, model_id
    except Exception as e:
        return None, str(e)

# ---------------------------
# Graph RAG core
# ---------------------------

def load_graph(graphml_path: str) -> nx.MultiDiGraph:
    """Loads a graph exported from your notebook (GraphML)."""
    G = nx.read_graphml(graphml_path)
    MG = nx.MultiDiGraph()
    MG.add_nodes_from(G.nodes(data=True))
    MG.add_edges_from(G.edges(data=True))
    return MG

def get_nodes_by_type(G: nx.MultiDiGraph, t: str) -> List[str]:
    return [n for n, d in G.nodes(data=True) if d.get("type") == t]

def get_skill_gap(G: nx.MultiDiGraph, career_title: str, user_skills: List[str]) -> List[Tuple[str, float]]:
    """
    Returns missing skills for a Career based on REQUIRES_SKILL edges.
    """
    career_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("type") == "Career" and d.get("title", "").lower() == career_title.lower()
    ]
    if not career_nodes:
        return []
    cnode = career_nodes[0]

    missing = []
    user_set = {s.strip().lower() for s in user_skills if s.strip()}
    for _, skill, ed in G.out_edges(cnode, data=True):
        if ed.get("rel") != "REQUIRES_SKILL":
            continue
        sname = G.nodes[skill].get("name", skill)
        if sname.lower() not in user_set:
            missing.append((sname, float(ed.get("weight", 1.0))))
    missing.sort(key=lambda x: x[1], reverse=True)
    return missing

def prereqs_missing(G: nx.MultiDiGraph, target_course: str, completed_courses: List[str], max_depth: int = 6) -> List[str]:
    """
    Returns prerequisite courses not in completed_courses reachable via PREREQ edges.
    """
    completed_set = {c.strip().lower() for c in completed_courses if c.strip()}
    course_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("type") == "Course" and (
            d.get("id", "").lower() == target_course.lower()
            or d.get("name", "").lower() == target_course.lower()
            or n.lower() == target_course.lower()
        )
    ]
    if not course_nodes:
        return []
    start = course_nodes[0]

    missing = set()
    frontier = [(start, 0)]
    seen = {start}
    while frontier:
        node, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        for _, pre, ed in G.out_edges(node, data=True):
            if ed.get("rel") != "PREREQ":
                continue
            if pre not in seen:
                seen.add(pre)
                frontier.append((pre, depth + 1))
            pre_id = G.nodes[pre].get("id", pre)
            pre_name = G.nodes[pre].get("name", pre_id)
            if pre_id.lower() not in completed_set and pre_name.lower() not in completed_set:
                missing.add(pre_name)
    return sorted(missing)

def recommend_courses_for_skills(
    G: nx.MultiDiGraph,
    missing_skills: List[str],
    completed_courses: List[str],
    top_k: int = 10
) -> List[Dict[str, Any]]:
    """
    Recommend courses that TEACHES_SKILL for many of the missing skills,
    while surfacing prerequisites.
    """
    missing_set = {s.lower() for s in missing_skills}
    completed_set = {c.strip().lower() for c in completed_courses if c.strip()}

    scores: Dict[str, set] = {}
    for u, v, ed in G.edges(data=True):
        if ed.get("rel") != "TEACHES_SKILL":
            continue
        if G.nodes[u].get("type") != "Course":
            continue
        sname = G.nodes[v].get("name", v)
        if sname.lower() in missing_set:
            scores.setdefault(u, set()).add(sname)

    ranked = sorted(scores.items(), key=lambda kv: len(kv[1]), reverse=True)
    out = []
    for course, covered in ranked[:top_k]:
        cid = G.nodes[course].get("id", course)
        cname = G.nodes[course].get("name", cid)
        if cid.lower() in completed_set or cname.lower() in completed_set:
            continue
        out.append({
            "course_id": cid,
            "course_name": cname,
            "covered_skills": sorted(list(covered)),
            "num_covered": len(covered),
            "missing_prereqs": prereqs_missing(G, cid, completed_courses)
        })
    return out

def extract_subgraph_evidence(
    G: nx.MultiDiGraph,
    career_title: str,
    user_skills: List[str],
    completed_courses: List[str],
    max_recos: int = 6
) -> Dict[str, Any]:
    missing = get_skill_gap(G, career_title, user_skills)
    missing_names = [m[0] for m in missing[:12]]
    recos = recommend_courses_for_skills(G, missing_names, completed_courses, top_k=max_recos)
    return {
        "career": career_title,
        "user_skills": user_skills,
        "completed_courses": completed_courses,
        "missing_skills_top": missing_names,
        "course_recommendations": recos
    }

# ---------------------------
# LLM prompts (Graph-RAG style)
# ---------------------------

SYSTEM_PROMPT = """You are a curriculum planning assistant.
You must ONLY use the provided EVIDENCE JSON to answer. Do not invent courses, skills, prerequisites, or facts.
If the evidence is missing required info, say what is missing and suggest how to add it to the graph.
Your output should be concise, practical, and structured."""

USER_PROMPT_TEMPLATE = """User question:
{question}

EVIDENCE (JSON):
{evidence_json}

Write:
1) A short answer (2-4 sentences)
2) Skill gaps (bullets)
3) Recommended courses (bullets; include missing prerequisites if any)
4) A simple next-term plan (max {max_courses} courses)
"""

def llm_explain(gen, question: str, evidence: Dict[str, Any], max_courses: int = 4) -> str:
    evidence_json = json.dumps(evidence, indent=2)
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n"
        + USER_PROMPT_TEMPLATE.format(
            question=question,
            evidence_json=evidence_json,
            max_courses=max_courses
        )
        + "\n<|assistant|>\n"
    )
    out = gen(prompt)[0]["generated_text"]
    if "<|assistant|>" in out:
        out = out.split("<|assistant|>", 1)[-1].strip()
    return out.strip()

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="Course → Skill → Career Graph-RAG", layout="wide")
st.title("🎓 Academic Curriculum Planner — Graph RAG (Course → Skill → Career)")
st.caption("Graph does retrieval + reasoning; LLM only explains using graph evidence.")

with st.sidebar:
    st.header("Setup")
    graphml_path = st.text_input("Path to GraphML exported from notebook", value="curriculum_graph.graphml")
    use_llm = st.toggle("Use Hugging Face LLM for explanation", value=True)
    max_courses = st.slider("Max courses to recommend for next term", 1, 6, 4)

    if st.button("Load graph"):
        try:
            G = load_graph(graphml_path)
            st.session_state["G"] = G
            st.success(f"Loaded graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
        except Exception as e:
            st.error(f"Failed to load graph: {e}")

G = st.session_state.get("G")
if not G:
    st.info("Load the graph from the sidebar first. (Export GraphML from your notebook.)")
    st.stop()

careers = sorted([G.nodes[n].get("title") for n in get_nodes_by_type(G, "Career") if G.nodes[n].get("title")])
courses = sorted([G.nodes[n].get("id") or G.nodes[n].get("name") for n in get_nodes_by_type(G, "Course")])

col1, col2 = st.columns(2)
with col1:
    career = st.selectbox("Target career", careers if careers else ["Data Scientist"])
    user_skills_str = st.text_area("Your skills (comma-separated)", value="Python, SQL")
with col2:
    completed = st.multiselect("Completed courses", options=courses, default=[])
    question = st.text_input("Ask a question", value="What should I take next to move toward this career?")

user_skills = [s.strip() for s in user_skills_str.split(",") if s.strip()]
completed_courses = completed

evidence = extract_subgraph_evidence(G, career, user_skills, completed_courses, max_recos=8)

st.subheader("📌 Graph retrieval result (evidence)")
st.json(evidence)

st.subheader("🧠 Explanation")
if use_llm:
    if "llm" not in st.session_state:
        with st.spinner("Loading Hugging Face model..."):
            gen, info = _try_load_llm()
            st.session_state["llm"] = gen
            st.session_state["llm_info"] = info

    gen = st.session_state.get("llm")
    if gen is None:
        st.warning(f"LLM could not be loaded: {st.session_state.get('llm_info')}\nShowing template explanation instead.")
        use_llm = False
    else:
        with st.spinner("Generating grounded explanation from evidence..."):
            answer = llm_explain(gen, question, evidence, max_courses=max_courses)
        st.markdown(answer)

if not use_llm:
    miss = evidence.get("missing_skills_top", [])
    recos = evidence.get("course_recommendations", [])
    st.markdown("**Short answer:** Based on the knowledge graph evidence, here are your top skill gaps and the best next courses.")
    st.markdown("**Skill gaps:**")
    st.markdown("\n".join([f"- {s}" for s in miss]) if miss else "- No missing skills found in graph.")
    st.markdown("**Recommended courses:**")
    if recos:
        for r in recos[:max_courses]:
            prereq = ", ".join(r["missing_prereqs"]) if r.get("missing_prereqs") else "None"
            st.markdown(f"- **{r['course_id']}** — {r['course_name']} (covers {r['num_covered']} skills) | Missing prereqs: {prereq}")
    else:
        st.markdown("- No course recommendations found for missing skills.")
