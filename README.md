# IBM Generative AI Engineering

Coursework and projects from the IBM Generative AI Engineering certification track
(IBM Skills Network). Each folder is a self-contained application.

| Folder | What it is | Stack |
|---|---|---|
| [`final_project/`](final_project) | Emotion detection web app. Submits text to a Watson NLP endpoint, returns five emotion scores and the dominant one. | Flask, Watson NLP |
| [`practice_project/`](practice_project) | Sentiment analysis web app. Same shape, BERT multilingual sentiment model, returns label and score. | Flask, Watson NLP |
| [`image_captioning_genai/`](image_captioning_genai) | Image captioning with BLIP. Three variants: a local-file script, a Gradio web app, and a scraper that captions every usable image on a page. | Gradio, HuggingFace `transformers`, BLIP |
| [`chatbot_transformers/`](chatbot_transformers) | Two terminal chatbots. One seq2seq (BlenderBot), one instruction-tuned causal LM (SmolLM2) with a rolling message history. | HuggingFace `transformers`, PyTorch |
| [`data_analysis_python/`](data_analysis_python) | Data Analysis with Python final assignment. King County house sales: cleaning, exploratory analysis, and regression models predicting price. | pandas, seaborn, scikit-learn |
| [`machine_learning_python/`](machine_learning_python) | Machine Learning with Python final project. Predicts whether it rains today in the Melbourne area from Australian weather data, comparing a random forest with logistic regression. | pandas, scikit-learn, seaborn |

---

## final_project — Emotion Detection

`EmotionDetection/emotion_detection.py` calls the Watson NLP
`emotion_aggregated-workflow_lang_en_stock` model and returns anger, disgust,
fear, joy, sadness, plus the dominant emotion via `max(emotions, key=emotions.get)`.

Blank or malformed input returns a dict of `None` values rather than raising, and
`server.py` turns that into a user-facing "Invalid text!" message instead of a 500.
`test_emotion_detection.py` covers all five emotions, one assertion each.

```bash
cd final_project && python server.py     # http://localhost:5000
```

## practice_project — Sentiment Analysis

Same architecture against `sentiment_aggregated-bert-workflow_lang_multi_stock`,
returning a label and a confidence score. `test_sentiment_analysis.py` checks the
positive, negative and neutral cases.

```bash
cd practice_project && python server.py
```

## image_captioning_genai — BLIP Captioning

Runs `Salesforce/blip-image-captioning-base` locally through `transformers`. No
API key required; the model downloads on first run.

| File | Purpose |
|---|---|
| `image_cap.py` | Caption a single local image. The minimal version. |
| `image_captioning_app.py` | Gradio web UI, upload an image and get a caption. |
| `automate_url_captioner.py` | Scrape a page and caption every usable image, writing results to `captions.txt`. |
| `hello.py` | Gradio warm-up exercise. |

`automate_url_captioner.py` is the substantial one. Beyond fetching and captioning
it handles the parts real pages break on: falls back through `src` → `data-src` →
`srcset`, resolves protocol-relative and root-relative URLs, skips SVGs and images
under 200 total pixels, and catches `OSError` separately so a file PIL cannot
decode is skipped rather than killing the run.

```bash
cd image_captioning_genai
pip install -r requirements.txt
python image_captioning_app.py     # Gradio UI
python automate_url_captioner.py   # writes captions.txt
```

---

## chatbot_transformers — Terminal Chatbots

Two approaches to the same problem, both running locally with no API key. Models
download on first run and cache.

| File | Model | Approach |
|---|---|---|
| `chatbot.py` | `facebook/blenderbot-400M-distill` | Seq2seq. History is joined into a single text prompt, trimmed to the last 6 lines. |
| `chatbot_llm.py` | `HuggingFaceTB/SmolLM2-360M-Instruct` | Causal LM. Structured `messages` list with roles, rendered via `apply_chat_template`. |

The contrast is the point: the seq2seq version hand-builds a prompt string, while
the instruction-tuned version hands the model a role-tagged conversation and lets
the tokenizer's chat template format it.

```bash
cd chatbot_transformers
pip install -r requirements.txt
python chatbot.py       # or: python chatbot_llm.py
```

Type `exit` to quit either one.

---

## data_analysis_python: King County House Sales

`House_Sales_in_King_Count_USA.ipynb` is the final assignment for the Data
Analysis with Python module: price prediction for homes sold in King County, WA
(21,613 sales). It works through ten questions, from cleaning to model evaluation.

| Step | Result |
|---|---|
| Cleaning | Replaced 13 missing `bedrooms` and 10 missing `bathrooms` values with the column mean |
| Exploration | Floor counts, a waterfront vs price boxplot, a `sqft_above` vs price regression plot |
| Linear regression, `sqft_living` alone | R² 0.493 |
| Linear regression, 11 features | R² 0.658 |
| Pipeline: scale, degree 2 polynomial, linear regression | R² 0.751 |
| Ridge (alpha 0.1), 85/15 train/test split | Test R² 0.648 |
| Ridge after a degree 2 polynomial transform | Test R² 0.700 |

The notebook was written for the Skills Network JupyterLite kernel (Pyodide), so
its setup cells use `piplite` and `pyodide.http.pyfetch` to install seaborn and
download the CSV. To run it in regular Jupyter, replace those cells with a
`pip install` and `pd.read_csv` on the dataset URL in the notebook.

## machine_learning_python: Rainfall Prediction (Australia)

`FinalProject_AUSWeather.ipynb` is the final project for the Machine Learning
with Python module. It uses Bureau of Meteorology observations (145,460 rows) to
predict whether it rains today in the Melbourne area.

| Step | Result |
|---|---|
| Cleaning | Dropped rows with any missing value, 56,420 left |
| Leakage fix | Renamed `RainToday`/`RainTomorrow` to `RainYesterday`/`RainToday`, so every feature is known before the prediction day |
| Scope | Melbourne, Melbourne Airport and Watsonia only (within 18 km), 7,557 rows |
| Feature engineering | `Date` replaced with a `Season` category |
| Class balance | 5,766 No vs 1,791 Yes (rain on about 24% of days), so always guessing "No" scores 76% |
| Random forest, grid search over 12 settings, stratified 5-fold CV | CV accuracy 0.85, test accuracy 0.84, recall on rain days 0.51 |
| Logistic regression, same pipeline, liblinear, L1/L2, class weights | Test accuracy 0.83, recall on rain days 0.51 |

Both models clear the 76% baseline but catch only about half of rainy days, which
is the real finding: accuracy flatters a model on imbalanced data.

Preprocessing is one `ColumnTransformer` (scaling for numeric columns, one-hot for
categoricals) inside a `Pipeline`, so cross-validation refits the scaler and
encoder on each training fold and nothing leaks from validation folds.

## Notes

All four course-page files in this repo arrived with collapsed newlines from
copy-paste and were repaired on 2026-08-25: `image_captioning_app.py`,
`practice_project/server.py`, and both test files. Three were `SyntaxError`s.
The fourth was quieter: every assertion in `test_sentiment_analysis.py` checked
`result_1`, so once it parsed it would have asserted that one positive result was
simultaneously positive, negative and neutral. Every file now compiles.

`chatbot_transformers/` needed the same treatment on 2026-08-26: `chatbot.py` did
not parse (`prompt` had dedented out of the loop) and read `conversation_history`
before it was ever assigned. `chatbot_llm.py` compiled fine but re-prepended the
system message on every turn, so it accumulated one copy per exchange and
gradually crowded the real conversation out of the context window.

`requirements.txt` in `image_captioning_genai/` is intentionally unpinned. The lab
environment's exact versions were never captured, and a guessed pin is worse than
no pin.

The Watson endpoints used by the two Flask apps are the Skills Network hosted
sandbox and need no credentials, which is why nothing here reads an API key. Any
future lab that does should use a `.env` file, already covered by `.gitignore`.
