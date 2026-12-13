import json, os, time
import streamlit as st
from groq import Groq

MODEL = "llama-3.3-70b-versatile"
MAX_ROUNDS = 2          # maximum review -> refine loops

def get_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")

def ask(system, prompt, as_json=False, retries=3):
    """One AI call with retries. Returns text, or a dict when as_json=True."""
    extra = {"response_format": {"type": "json_object"}} if as_json else {}
    error = None
    for attempt in range(retries):
        try:
            r = Groq(api_key=get_key()).chat.completions.create(
                model=MODEL, temperature=0.4, **extra,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}])
            text = r.choices[0].message.content
            return json.loads(text) if as_json else text
        except Exception as e:
            error = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"AI call failed after {retries} tries: {error}")

def all_notes(ctx):
    return "\n\n".join(c["text"] for c in ctx["content"])

# ---------- STAGE 1: PLANNING ----------
def plan_stage(ctx):
    p = ask("You are a curriculum planner. Reply with JSON only.",
        f"""Plan a study pack. Topic: {ctx['topic']}. Student notes: {ctx['notes']}.
Level: {ctx['level']}. Goal: {ctx['goal']}. Days available: {ctx['days']}.
Return JSON: {{"objectives": ["3-5 learning objectives"],
"sections": [{{"title": "...", "key_points": ["..."]}}],
"study_plan": ["Day 1: ...", "Day 2: ..."]}}
Use 3-5 sections and one study_plan entry per day.""", as_json=True)
    if not p.get("sections"):
        raise ValueError("Planner returned no sections")
    ctx["plan"] = p

# ---------- STAGE 2: CONTENT GENERATION ----------
def content_stage(ctx):
    ctx["content"] = []
    for s in ctx["plan"]["sections"]:
        try:
            done = [c["title"] for c in ctx["content"]]
            text = ask("You are an expert tutor.",
                f"""Write study notes for the section "{s.get('title')}" for a {ctx['level']} student.
Cover these points: {s.get('key_points')}.
Overall objectives: {ctx['plan'].get('objectives')}.
Sections already written (do not repeat them): {done}.
Use clear Markdown and end with 3 flashcards in the form 'Q: ... A: ...'.""")
            ctx["content"].append({"title": s.get("title", "Section"), "text": text})
        except Exception as e:
            ctx["warnings"].append(f"Section skipped ({s.get('title')}): {e}")
    if not ctx["content"]:
        raise RuntimeError("No sections could be generated")

# ---------- STAGE 3: ASSESSMENT ----------
def assess_stage(ctx):
    r = ask("You are an exam writer. Reply with JSON only.",
        f"""Write 5 multiple-choice questions based ONLY on these notes:
{all_notes(ctx)[:6000]}
Return JSON: {{"quiz": [{{"question": "...", "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
"answer": "A", "explanation": "..."}}]}}""", as_json=True)
    ctx["quiz"] = r.get("quiz", [])

# ---------- STAGE 4: REVIEW ----------
def review_stage(ctx):
    r = ask("You are a strict academic reviewer. Reply with JSON only.",
        f"""Review this study pack for a {ctx['level']} student whose goal is "{ctx['goal']}".
Objectives: {ctx['plan'].get('objectives')}
Notes: {all_notes(ctx)[:6000]}
Quiz: {json.dumps(ctx.get('quiz', []))[:2000]}
Check accuracy, clarity, level fit, objective coverage and quiz quality.
Return JSON: {{"score": 1-10, "approved": true or false, "issues": ["specific problems"]}}""", as_json=True)
    r["score"] = int(str(r.get("score", 0)).split("/")[0])
    ctx["review"] = r

# ---------- STAGE 5: REFINEMENT ----------
def refine_stage(ctx):
    issues = ctx["review"].get("issues", [])
    for c in ctx["content"]:
        try:
            c["text"] = ask("You are an expert editor.",
                f"""Improve these notes by fixing these issues: {issues}.
Keep the structure and flashcards. Return only the improved Markdown.

{c['text']}""")
        except Exception as e:
            ctx["warnings"].append(f"Could not refine '{c['title']}': {e}")

# ---------- WORKFLOW RUNNER ----------
def step(ctx, label, fn, critical=False):
    with st.status(label) as s:
        try:
            fn(ctx)
            s.update(label=f"✅ {label}", state="complete")
        except Exception as e:
            ctx["warnings"].append(f"{label} failed: {e}")
            s.update(label=f"❌ {label} failed", state="error")
            if critical:
                st.error(f"Cannot continue: {e}")
                st.stop()

def run_workflow(ctx):
    step(ctx, "Stage 1: Planning", plan_stage, critical=True)
    step(ctx, "Stage 2: Content generation", content_stage, critical=True)
    step(ctx, "Stage 3: Assessment", assess_stage)
    for i in range(MAX_ROUNDS):
        ctx.pop("review", None)
        step(ctx, f"Stage 4: Review (round {i + 1})", review_stage)
        r = ctx.get("review")
        if not r or r.get("approved") or r["score"] >= 8:
            break
        step(ctx, f"Stage 5: Refinement (round {i + 1})", refine_stage)
        step(ctx, "Stage 3: Re-assessment", assess_stage)

def to_markdown(ctx):
    p = ctx["plan"]
    md = f"# Study Pack: {ctx['topic']}\n\n## Objectives\n"
    md += "\n".join(f"- {o}" for o in p.get("objectives", []))
    md += "\n\n## Study Plan\n" + "\n".join(f"- {d}" for d in p.get("study_plan", []))
    for c in ctx["content"]:
        md += f"\n\n## {c['title']}\n\n{c['text']}"
    md += "\n\n## Quiz\n"
    for i, q in enumerate(ctx.get("quiz", []), 1):
        md += f"\n{i}. {q.get('question')}\n" + "\n".join(f"   - {o}" for o in q.get("options", []))
        md += f"\n   **Answer:** {q.get('answer')} - {q.get('explanation')}\n"
    return md

# ---------- USER INTERFACE ----------
st.set_page_config(page_title="AI Study Pack Generator", page_icon="📚")
st.title("📚 AI Study Pack Generator")
st.caption("Multi-stage AI workflow: Plan → Generate → Assess → Review → Refine")

with st.form("inputs"):
    topic = st.text_input("Topic", placeholder="e.g. Photosynthesis")
    notes = st.text_area("Your notes (optional)")
    c1, c2, c3 = st.columns(3)
    level = c1.selectbox("Level", ["Beginner", "Intermediate", "Advanced"])
    goal = c2.selectbox("Goal", ["Understand the basics", "Prepare for an exam", "Quick revision"])
    days = c3.slider("Days available", 1, 14, 7)
    go = st.form_submit_button("Generate study pack", type="primary")

if go:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()
    if not get_key():
        st.error("GROQ_API_KEY is missing. Add it in Streamlit secrets.")
        st.stop()
    ctx = {"topic": topic, "notes": notes, "level": level, "goal": goal,
           "days": days, "warnings": []}
    run_workflow(ctx)
    st.session_state["ctx"] = ctx

ctx = st.session_state.get("ctx")
if ctx:
    t1, t2, t3, t4 = st.tabs(["🗺️ Plan", "📖 Notes", "📝 Quiz", "🔍 Review"])
    with t1:
        st.subheader("Objectives")
        for o in ctx["plan"].get("objectives", []):
            st.write("•", o)
        st.subheader("Study plan")
        for d in ctx["plan"].get("study_plan", []):
            st.write("•", d)
    with t2:
        for c in ctx["content"]:
            st.markdown(f"## {c['title']}\n\n{c['text']}")
            st.divider()
    with t3:
        for i, q in enumerate(ctx.get("quiz", []), 1):
            st.markdown(f"**Q{i}. {q.get('question')}**")
            for o in q.get("options", []):
                st.write(o)
            with st.expander("Show answer"):
                st.write(f"{q.get('answer')} - {q.get('explanation')}")
    with t4:
        r = ctx.get("review")
        if r:
            st.metric("Quality score", f"{r['score']}/10")
            for issue in r.get("issues", []):
                st.write("•", issue)
        for w in ctx["warnings"]:
            st.warning(w)
    st.download_button("⬇️ Download study pack (.md)", to_markdown(ctx), "study_pack.md")
