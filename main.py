import os
import json
import base64

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Reads the key from an environment variable instead of hardcoding it.
# Set it before running: export GEMINI_API_KEY="your-key-here"
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set")

client = genai.Client(api_key=API_KEY)


class AnalyzeRequest(BaseModel):
    image: str  # Base64 string, possibly with a data URL header
    destination: str
    currentLocation: str
    heading: float | None = None


@app.post("/analyze")
async def analyze(data: AnalyzeRequest):
    try:
        header, encoded = data.image.split(",", 1) if "," in data.image else ("", data.image)
        image_bytes = base64.b64decode(encoded)

        prompt = f"""
        You are an AI indoor navigation assistant.
        The user is trying to reach:
        DESTINATION: {data.destination}
        STARTING FROM: {data.currentLocation}
        CURRENT COMPASS HEADING (degrees, may be unavailable or drift indoors): {data.heading if data.heading is not None else "unknown"}

        Analyze ONLY the uploaded photo of the indoor space. Find:
        1. Hallways, doorways, and corridors.
        2. Room numbers, floor signage, or directional signs.
        3. Potential indoor obstacles (stairs, furniture, closed doors).

        IMPORTANT: You cannot see which way the user is actually facing relative to the destination —
        you only have this single photo, optional heading, and prior steps. If the photo doesn't give
        enough information to confidently pick a direction (e.g. a blank wall, dead end, or ambiguous
        open space), set a LOW confidence (below 0.5) and phrase the instruction as asking the user to
        slowly pan the camera left or right, or describe a nearby sign/landmark, rather than guessing
        a direction with false confidence.

        Return ONLY a JSON object with exactly these fields:
        {{
            "instruction": "Short clear friendly instruction",
            "direction": "straight" | "left" | "right" | "arrive",
            "landmark": "Major visual identifier landmark",
            "distance": "e.g. 20 m",
            "confidence": 0.95,
            "arrived": false
        }}
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        # Return a real JSON object, not a raw string, so the frontend
        # doesn't have to guess whether it needs a second JSON.parse().
        return json.loads(response.text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}
