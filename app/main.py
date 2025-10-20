from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import csv
import os

app = FastAPI(title="Scholarship Matcher", version="0.1.0")

# Basic CORS for local dev and Render
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATASET_PATH = os.getenv("SCHOLARSHIPS_CSV", "/workspace/data/scholarships.csv")

class UserProfile(BaseModel):
    name: Optional[str] = None
    gpa: Optional[float] = Field(default=None, ge=0.0, le=4.0)
    major: Optional[str] = None
    interests: Optional[List[str]] = None
    location: Optional[str] = None
    financial_need: Optional[bool] = None

class Scholarship(BaseModel):
    id: str
    name: str
    min_gpa: Optional[float] = None
    majors: Optional[List[str]] = None
    interests: Optional[List[str]] = None
    location: Optional[str] = None
    need_based: Optional[bool] = None
    amount: Optional[int] = None
    url: Optional[str] = None

class MatchResponse(BaseModel):
    matches: List[Scholarship]

@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


def load_scholarships(csv_path: str) -> List[Scholarship]:
    if not os.path.exists(csv_path):
        return []
    results: List[Scholarship] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            majors = [m.strip() for m in row.get("majors", "").split("|") if m.strip()]
            interests = [i.strip() for i in row.get("interests", "").split("|") if i.strip()]
            try:
                min_gpa = float(row["min_gpa"]) if row.get("min_gpa") else None
            except ValueError:
                min_gpa = None
            try:
                amount = int(row["amount"]) if row.get("amount") else None
            except ValueError:
                amount = None
            need_based = None
            nb_raw = (row.get("need_based") or "").strip().lower()
            if nb_raw in ("true", "yes", "1"): need_based = True
            if nb_raw in ("false", "no", "0"): need_based = False

            results.append(Scholarship(
                id=row.get("id") or row.get("name") or "unknown",
                name=row.get("name") or "Unnamed Scholarship",
                min_gpa=min_gpa,
                majors=majors or None,
                interests=interests or None,
                location=row.get("location") or None,
                need_based=need_based,
                amount=amount,
                url=row.get("url") or None,
            ))
    return results


def score_match(profile: UserProfile, s: Scholarship) -> float:
    score = 0.0
    if s.min_gpa is not None and profile.gpa is not None:
        if profile.gpa >= s.min_gpa:
            score += 1.0
        else:
            return 0.0
    if s.majors and profile.major:
        if profile.major.lower() in [m.lower() for m in s.majors]:
            score += 1.0
    if s.interests and profile.interests:
        profile_interests_lower = {i.lower() for i in profile.interests}
        if any(i.lower() in profile_interests_lower for i in s.interests):
            score += 1.0
    if s.location and profile.location:
        if s.location.lower() == profile.location.lower():
            score += 0.5
    if s.need_based is not None and profile.financial_need is not None:
        if s.need_based == profile.financial_need:
            score += 0.5
    if s.amount is not None:
        # prefer higher amounts slightly
        score += min(s.amount / 10000.0, 1.0) * 0.5
    return score


@app.post("/match", response_model=MatchResponse)
async def match_scholarships(profile: UserProfile) -> MatchResponse:
    scholarships = load_scholarships(DATASET_PATH)
    if not scholarships:
        raise HTTPException(status_code=500, detail="Scholarships dataset not found")

    # Optional: use watsonx to re-rank
    use_watsonx = os.getenv("USE_WATSONX", "false").lower() in ("1", "true", "yes")
    if use_watsonx:
        try:
            reranked = watsonx_rerank(profile, scholarships)
            scholarships = reranked
        except Exception as e:
            # Fallback to heuristic ranking if watsonx fails
            pass

    scored = [
        (score_match(profile, s), s) for s in scholarships
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [s for sc, s in scored if sc > 0][:20]
    return MatchResponse(matches=top)


def watsonx_rerank(profile: UserProfile, scholarships: List[Scholarship]) -> List[Scholarship]:
    # Lazy import to avoid mandatory dependency
    from ibm_watsonx_ai.foundation_models import Model
    from ibm_watsonx_ai import Credentials

    api_key = os.getenv("WATSONX_API_KEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

    if not api_key or not project_id:
        return scholarships

    creds = Credentials(api_key=api_key, url=url)

    model_id = os.getenv("WATSONX_MODEL", "ibm/granite-embedding-128k-english")
    # Here we would embed profile and items, then compute similarity
    # For simplicity, we ask the model to score each scholarship given the profile text.

    profile_text = " ".join([
        f"Name: {profile.name}",
        f"GPA: {profile.gpa}",
        f"Major: {profile.major}",
        f"Interests: {', '.join(profile.interests or [])}",
        f"Location: {profile.location}",
        f"Financial need: {profile.financial_need}",
    ])

    prompt_prefix = (
        "You are ranking scholarships for a student profile. "
        "Return a JSON list of objects with 'id' and 'score' from 0 to 1, higher is better. "
        "Consider GPA thresholds, major, interests overlap, location fit, and need-based matching."
    )

    llm = Model(model_id=model_id, params={"decoding_method": "greedy", "max_new_tokens": 256}, credentials=creds, project_id=project_id)

    items_text = []
    for s in scholarships:
        items_text.append(f"id={s.id}; name={s.name}; min_gpa={s.min_gpa}; majors={s.majors}; interests={s.interests}; location={s.location}; need_based={s.need_based}; amount={s.amount}")

    prompt = f"{prompt_prefix}\nPROFILE: {profile_text}\nSCHOLARSHIPS:\n" + "\n".join(items_text)

    try:
        raw = llm.generate_text(prompt)
        # Try to parse a JSON-like response for re-ranking
        import json, re
        json_str = None
        for match in re.finditer(r"\[.*\]", raw, flags=re.S):
            try:
                json.loads(match.group(0))
                json_str = match.group(0)
                break
            except Exception:
                continue
        if not json_str:
            return scholarships
        scored = json.loads(json_str)
        score_map = {str(item.get("id")): float(item.get("score", 0)) for item in scored}
        # sort by model score then fallback to heuristic score
        ranked = sorted(
            scholarships,
            key=lambda s: (score_map.get(str(s.id), 0.0), score_match(profile, s)),
            reverse=True,
        )
        return ranked
    except Exception:
        return scholarships


# Serve the simple frontend for convenience in single-container deployments
FRONTEND_DIR = os.getenv("FRONTEND_DIR", "/workspace/frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def root_index() -> str:
        index_path = os.path.join(FRONTEND_DIR, "index.html")
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return "<h1>Scholarship Matcher</h1><p>Frontend not found.</p>"
