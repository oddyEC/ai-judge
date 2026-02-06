# 🧑‍⚖️ AI Judge Agent

A modular agent that evaluates **text** and **video** content, producing three assessments: whether the content is AI-generated or human-generated, a virality score predicting social performance, and a distribution analysis identifying the best audiences and platforms. The agent uses Google Gemini for reasoning over content features — heuristic text metrics for text, sampled frames for video — and runs all three scoring dimensions in parallel for fast results.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                      JudgeAgent                          │
│                    (orchestrator)                         │
├──────────────┬──────────────┬────────────────────────────┤
│  Analyzers   │   Scoring    │        Interfaces          │
│              │   (LLM)      │                            │
│ TextAnalyzer │ Authenticity  │  CLI  (Typer + Rich)      │
│ VideoAnalyzer│ Virality      │  REST API (FastAPI)       │
│              │ Distribution  │                            │
└──────────────┴──────────────┴────────────────────────────┘
```

**Flow:**
1. **Analyzer** extracts features (text statistics / video frames + metadata)
2. **Three scoring modules** run concurrently against Gemini with tailored system prompts
3. Results are assembled into a structured `JudgeResult` and returned

---

## 🚀 How to Run

### Prerequisites

- **Python 3.11+**
- **Google AI API key** (get one free at [aistudio.google.com](https://aistudio.google.com/apikey))
- **FFmpeg** (optional, only needed if OpenCV can't decode your video format)

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/ai-judge.git
cd ai-judge

# Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure your API key
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=...
```

### CLI Usage

```bash
# Evaluate text directly
python main.py text "Breaking: Scientists discover New species of deep-sea fish that glows in 12 different colors"

# Evaluate text from a file
python main.py text --file my_post.txt

# Pipe text from stdin
echo "Your content here" | python main.py text

# Evaluate a video by URL
python main.py video "https://example.com/video.mp4"

# Evaluate a local video file
python main.py video ./my_video.mp4

# Output raw JSON (for piping to other tools)
python main.py text "Some content" --json

# Start the REST API server
python main.py serve --port 8000
```

### REST API

```bash
# Start the server
python main.py serve

# Health check
curl http://localhost:8000/health

# Evaluate text
curl -X POST http://localhost:8000/judge/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Your content here"}'

# Evaluate video by URL
curl -X POST http://localhost:8000/judge/video/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/video.mp4"}'

# Upload and evaluate a video file
curl -X POST http://localhost:8000/judge/video/upload \
  -F "file=@my_video.mp4"

# Interactive API docs
open http://localhost:8000/docs
```

### Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Output Format

Every evaluation returns a `JudgeResult` with:

| Field | Description |
|---|---|
| `content_type` | `"text"` or `"video"` |
| `summary` | Brief description of what the content is about |
| `authenticity.label` | `"ai-generated"`, `"human-generated"`, or `"mixed"` |
| `authenticity.confidence` | 0.0 – 1.0 confidence score |
| `authenticity.reasoning` | Explanation of the prediction |
| `authenticity.signals` | Specific signals that informed the prediction |
| `virality.score` | 0 – 10 virality potential |
| `virality.reasoning` | Explanation of the score |
| `virality.strengths` | Factors that boost virality |
| `virality.weaknesses` | Factors that limit virality |
| `distribution.segments[]` | Target audiences with platform and relevance |
| `distribution.recommended_platforms` | Best platforms for distribution |
| `distribution.reasoning` | Overall distribution strategy rationale |

---

## 🤔 Assumptions

1. **LLM as the core judge.** Detecting AI-generated content is a fundamentally hard problem. Statistical classifiers exist but have high false-positive rates and degrade quickly as generative models improve. I chose to use Google Gemini as the reasoning engine — the same way a human expert would evaluate content — providing it with both quantitative features (entropy, lexical diversity, repetition) and the raw content. This is a pragmatic choice that trades compute cost for flexibility and explainability.

2. **Video analysis via frame sampling.** Full video understanding (temporal dynamics, audio, etc.) is beyond what current vision-language models handle in a single API call. Instead, I sample evenly-spaced frames and send them as inline images to Gemini's multimodal capability. This captures visual style, production quality, and text overlays effectively, though it misses audio and motion-specific signals.

3. **Virality is scored 0–10 with calibrated expectations.** Most content should score 3–5. The scoring prompt explicitly instructs the model to be realistic and reserves 8+ for truly exceptional content, based on principles from social media analytics (emotional trigger, hook strength, shareability, simplicity, identity signaling, timeliness).

4. **Distribution analysis should be specific.** Rather than vague demographics ("millennials"), the system is prompted to identify specific communities, subreddits, Twitter niches, and subcultures. This is more actionable for content creators.

5. **"Mixed" is a valid authenticity label.** Real-world content increasingly blends human and AI contributions (human script + AI voice, AI-drafted + human-edited). The model can express this nuance.

6. **All three scoring dimensions run in parallel** via `asyncio.gather` to minimize latency. Each dimension has its own specialized system prompt, giving the LLM focused context for each task rather than asking it to do everything in one call.

---

## 🔧 What I Would Improve With More Time

1. **Audio analysis for video.** Extract and transcribe audio (via Whisper), then analyze the transcript alongside visual frames. This would catch AI-generated voiceovers, text-to-speech patterns, and provide richer context.

2. **Statistical AI detection models.** Integrate dedicated detectors like GPTZero, Originality.ai, or fine-tuned classifiers as a secondary signal alongside the LLM judgment — an ensemble approach would be more robust.

3. **Temporal video analysis.** Instead of independent frames, analyze motion consistency, scene transitions, and temporal coherence. AI-generated videos often have subtle frame-to-frame artifacts.

4. **Caching and rate limiting.** Add Redis-backed caching for repeated evaluations and rate limiting to protect the API and manage Gemini API costs.

5. **Evaluation benchmarks.** Build a labeled test set of known AI-generated and human-generated content to measure precision/recall and track regressions over time.

6. **Streaming results.** Use Server-Sent Events or WebSockets to stream partial results (e.g., show authenticity as soon as it's ready while virality is still computing).

7. **Platform-specific scoring.** Virality means different things on TikTok vs LinkedIn. Allow the user to specify a target platform and tailor the analysis accordingly.

8. **Confidence calibration.** Track prediction accuracy over time and calibrate the confidence scores so that "80% confident" actually means correct ~80% of the time.

---

## 📁 Project Structure

```
ai-judge/
├── main.py                        # Entry point
├── cli.py                         # CLI interface (Typer + Rich)
├── api/
│   ├── app.py                     # FastAPI application & routes
│   └── __init__.py
├── judge/
│   ├── agent.py                   # JudgeAgent orchestrator
│   ├── config.py                  # Settings from environment
│   ├── models.py                  # Pydantic request/response schemas
│   ├── analyzers/
│   │   ├── base.py                # Abstract analyzer interface
│   │   ├── text.py                # Text feature extraction
│   │   └── video.py               # Video frame extraction
│   ├── scoring/
│   │   ├── llm_helpers.py         # Shared LLM interaction utilities
│   │   ├── authenticity.py        # AI vs human detection
│   │   ├── virality.py            # Virality scoring
│   │   └── distribution.py        # Audience & platform analysis
│   └── utils/
│       └── video.py               # Video download & processing
├── tests/
│   ├── test_text_analyzer.py      # Text analyzer unit tests
│   ├── test_models.py             # Pydantic model validation tests
│   └── test_api.py                # API endpoint tests (mocked)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 📜 License

MIT
