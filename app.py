from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from typing import Optional

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback_context, dcc, html
from dash.exceptions import PreventUpdate
from PIL import Image, UnidentifiedImageError

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None

from engine import ImageEngine
from local_models import MODEL_ROOT, discover_local_models, infer_model_bias
from style_prompts import STYLE_PROMPTS

if register_heif_opener is not None:
    register_heif_opener()


LOCAL_MODELS = discover_local_models()
DEFAULT_MODEL_PATH = LOCAL_MODELS[0]["value"] if LOCAL_MODELS else None
QUALITY_PRESETS = {
    "balanced": {
        "label": "Balanced",
        "first_pass_size": 512,
        "target_size": 512,
        "detail_boost": 1.15,
        "refinement_steps": 4,
        "refinement_strength": 0.15,
        "eta_factor": 1.2,
    },
    "high": {
        "label": "High Detail",
        "first_pass_size": 512,
        "target_size": 640,
        "detail_boost": 1.25,
        "refinement_steps": 12,
        "refinement_strength": 0.25,
        "eta_factor": 1.8,
    },
    "ultra": {
        "label": "Ultra Detail",
        "first_pass_size": 512,
        "target_size": 768,
        "detail_boost": 1.35,
        "refinement_strength": 0.22,
        "refinement_steps": 16,
        "eta_factor": 2.4,
    },
}
PRESERVE_PROMPT = (
    "same person, preserve facial structure, preserve facial features, preserve expression, preserve hairstyle, "
    "consistent identity, accurate facial proportions, natural face symmetry"
)
PRESERVE_NEGATIVE = (
    "changed identity, caricature, warped face, asymmetrical eyes, distorted mouth, deformed facial features, "
    "bad anatomy, malformed face, unnatural facial structure, mutated face"
)
PARAMETER_HELP = [
    html.Strong("Strength"),
    html.Span(": lower keeps your original photo; higher restyles more aggressively."),
    html.Br(),
    html.Strong("Guidance"),
    html.Span(": higher follows the style prompt more strongly, but too high can create artifacts."),
    html.Br(),
    html.Strong("Steps"),
    html.Span(": more steps usually means better detail, but it also takes longer."),
    html.Br(),
    html.Strong("Seed"),
    html.Span(": reuse the same seed to recreate a similar result again."),
    html.Br(),
    html.Strong("Style Boost"),
    html.Span(": pushes the style prompt harder without needing extreme guidance."),
]

engine = ImageEngine(model_id=DEFAULT_MODEL_PATH, use_cpu_offload=True, local_files_only=True)
job_lock = threading.Lock()
jobs: dict[str, dict] = {}

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "AnimeForge"
server = app.server


def pil_to_data_url(image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{image_format.lower()};base64,{encoded}"


def decode_upload(contents: str) -> Image.Image:
    _, content_string = contents.split(",", 1)
    decoded = base64.b64decode(content_string)
    try:
        return Image.open(io.BytesIO(decoded)).convert("RGB")
    except UnidentifiedImageError as exc:
        heic_hint = ""
        if register_heif_opener is None:
            heic_hint = " Install `pillow-heif` to open HEIC/HEIF images."
        raise ValueError(f"Unsupported image format or corrupt file.{heic_hint}") from exc


def download_payload_from_data_url(data_url: str, filename: str) -> dict:
    _, content_string = data_url.split(",", 1)
    return {
        "content": content_string,
        "filename": filename,
        "base64": True,
        "type": "image/png",
    }


def format_seconds(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--"
    total_seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def estimate_total_seconds(steps: int, quality_key: str) -> int:
    preset = QUALITY_PRESETS[quality_key]
    total_steps = steps + preset["refinement_steps"]
    return max(15, int(total_steps * 2.8 * preset["eta_factor"]))


def create_result_markup(title: str, image_src: str):
    return html.Div(
        [
            html.Div(title, className="image-caption"),
            html.Img(src=image_src, className="preview-image"),
        ]
    )


def build_prompts(
    style_key: str,
    style_boost: int,
    preserve_subject: bool,
    custom_prompt: Optional[str],
    custom_negative_prompt: Optional[str],
) -> tuple[str, str]:
    style_config = STYLE_PROMPTS[style_key]
    prompt_parts = [style_config["prompt"]]
    negative_parts = [style_config["negative_prompt"]]

    if preserve_subject:
        prompt_parts.append(PRESERVE_PROMPT)
        negative_parts.append(PRESERVE_NEGATIVE)

    boost_levels = style_config.get("boost_levels", [])
    capped_boost = min(max(int(style_boost), 0), 2)
    for level_text in boost_levels[:capped_boost]:
        prompt_parts.append(level_text)

    if custom_prompt and custom_prompt.strip():
        prompt_parts.append(custom_prompt.strip())

    if custom_negative_prompt and custom_negative_prompt.strip():
        negative_parts.append(custom_negative_prompt.strip())

    prompt_text = ", ".join(prompt_parts)
    negative_text = ", ".join(negative_parts)

    def clamp_text(text: str, max_words: int) -> str:
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])

    return clamp_text(prompt_text, 42), clamp_text(negative_text, 36)


def build_model_advice(model_path: Optional[str], style_key: str) -> tuple[str, str]:
    if not model_path:
        return "warning", f"No local model selected. Add a Diffusers model under {MODEL_ROOT}."

    bias = infer_model_bias(model_path)
    style_config = STYLE_PROMPTS[style_key]
    wanted_bias = style_config.get("recommended_model_bias", "general")
    model_name = model_path.split("\\")[-1].split("/")[-1]

    if wanted_bias == "general" and bias == "anime":
        return (
            "info",
            f"{model_name} looks anime-oriented. It can still work here, but these presets are tuned for broader illustration and cinematic styles.",
        )

    if bias == "general":
        return (
            "good",
            f"{model_name} is a general model, which matches these grounded portrait and illustration presets well.",
        )

    return (
        "good",
        f"{model_name} looks like a {bias} model, which is still suitable for these grounded local stylization presets.",
    )


def job_snapshot(job_id: Optional[str]) -> Optional[dict]:
    if not job_id:
        return None
    with job_lock:
        job = jobs.get(job_id)
        return None if job is None else dict(job)


def run_generation_job(
    job_id: str,
    model_path: str,
    uploaded_contents: str,
    style_key: str,
    strength: float,
    guidance_scale: float,
    steps: int,
    seed: Optional[int],
    quality_key: str,
    style_boost: int,
    preserve_subject: bool,
    custom_prompt: Optional[str],
    custom_negative_prompt: Optional[str],
) -> None:
    started_at = time.time()
    preset = QUALITY_PRESETS[quality_key]
    with job_lock:
        jobs[job_id].update({"status": "running", "started_at": started_at})

    try:
        input_image = decode_upload(uploaded_contents)
        style_config = STYLE_PROMPTS[style_key]
        prompt_text, negative_prompt_text = build_prompts(
            style_key,
            style_boost,
            preserve_subject,
            custom_prompt,
            custom_negative_prompt,
        )

        def progress_callback(step_index: int, total_steps: int, elapsed: float, eta: Optional[float]) -> None:
            progress_value = int((step_index / max(total_steps, 1)) * 100)
            with job_lock:
                if job_id in jobs:
                    jobs[job_id].update(
                        {
                            "status": "running",
                            "step": step_index,
                            "total_steps": total_steps,
                            "progress_value": progress_value,
                            "elapsed": elapsed,
                            "eta": eta,
                            "message": f"Generating step {step_index}/{total_steps}",
                        }
                    )

        result = engine.generate(
            input_image,
            prompt_text,
            model_path=model_path,
            negative_prompt=negative_prompt_text,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(steps),
            seed=int(seed) if seed is not None else None,
            target_size=preset["target_size"],
            first_pass_size=preset["first_pass_size"],
            detail_boost=preset["detail_boost"] * float(style_config.get("detail_boost_multiplier", 1.0)),
            refinement_steps=preset["refinement_steps"],
            refinement_strength=preset["refinement_strength"],
            progress_callback=progress_callback,
        )
        result_src = pil_to_data_url(result)

        with job_lock:
            if job_id in jobs:
                jobs[job_id].update(
                    {
                        "status": "completed",
                        "progress_value": 100,
                        "step": steps + preset["refinement_steps"],
                        "total_steps": steps + preset["refinement_steps"],
                        "elapsed": time.time() - started_at,
                        "eta": 0,
                        "message": "Generation complete.",
                        "result_src": result_src,
                        "result_title": f"{style_config['label']} result",
                    }
                )
    except Exception as exc:
        with job_lock:
            if job_id in jobs:
                jobs[job_id].update(
                    {
                        "status": "error",
                        "message": f"Generation failed: {exc}",
                        "error": str(exc),
                        "eta": None,
                    }
                )


app.layout = dbc.Container(
    [
        dcc.Store(id="generated-image-store"),
        dcc.Store(id="job-store"),
        dcc.Interval(id="progress-interval", interval=1000, n_intervals=0, disabled=True),
        html.Div(
            [
                html.Div("AnimeForge", className="hero-title"),
                html.P(
                    "Offline-first local image stylizer for cinematic, illustrative, and poster-style looks.",
                    className="hero-subtitle",
                ),
            ],
            className="hero-panel",
        ),
        html.Div(
            [
                html.Strong("Local-only mode"),
                html.Span(
                    f"  Models are loaded only from {MODEL_ROOT}. No online model download happens from the app."
                ),
            ],
            className="offline-banner",
        ),
        html.Div(id="model-advice-banner", className="advice-banner"),
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.Div(
                            [
                                html.H2("Source", className="panel-title"),
                                dcc.Upload(
                                    id="upload-image",
                                    children=html.Div(
                                        [
                                            html.Span("Drag and drop an image here"),
                                            html.Br(),
                                            html.Span("or click to browse", className="upload-hint"),
                                        ]
                                    ),
                                    className="upload-box",
                                    multiple=False,
                                ),
                                html.Div(
                                    id="source-preview",
                                    className="image-frame empty-state",
                                    children="Upload a JPG, PNG, HEIC, or HEIF image to begin.",
                                ),
                            ],
                            className="panel-card",
                        )
                    ],
                    lg=6,
                ),
                dbc.Col(
                    [
                        html.Div(
                            [
                                html.H2("Result", className="panel-title"),
                                html.Div(
                                    id="result-preview",
                                    className="image-frame empty-state",
                                    children="Your stylized image will appear here.",
                                ),
                            ],
                            className="panel-card",
                        )
                    ],
                    lg=6,
                ),
            ],
            className="g-4",
        ),
        html.Div(
            [
                html.H2("Controls", className="panel-title"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Local Model", className="control-label"),
                                dcc.Dropdown(
                                    id="model-dropdown",
                                    options=LOCAL_MODELS,
                                    value=DEFAULT_MODEL_PATH,
                                    clearable=False,
                                    placeholder="Copy a Diffusers model into models/sd first",
                                    className="dash-dropdown",
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Style", className="control-label"),
                                dcc.Dropdown(
                                    id="style-dropdown",
                                    options=[
                                        {"label": config["label"], "value": key}
                                        for key, config in STYLE_PROMPTS.items()
                                    ],
                                    value="cinematic_portrait",
                                    clearable=False,
                                    className="dash-dropdown",
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Quality", className="control-label"),
                                dcc.Dropdown(
                                    id="quality-dropdown",
                                    options=[
                                        {"label": preset["label"], "value": key}
                                        for key, preset in QUALITY_PRESETS.items()
                                    ],
                                    value="high",
                                    clearable=False,
                                    className="dash-dropdown",
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-4",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Strength", className="control-label"),
                                dcc.Slider(
                                    id="strength-slider",
                                    min=0.2,
                                    max=0.8,
                                    step=0.05,
                                    value=0.30,
                                    marks={0.2: "0.20", 0.30: "0.30", 0.8: "0.80"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Guidance", className="control-label"),
                                dcc.Slider(
                                    id="guidance-slider",
                                    min=5.0,
                                    max=12.0,
                                    step=0.5,
                                    value=8.0,
                                    marks={5: "5", 8.0: "8.0", 12: "12"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Steps", className="control-label"),
                                dcc.Slider(
                                    id="steps-slider",
                                    min=12,
                                    max=40,
                                    step=1,
                                    value=28,
                                    marks={12: "12", 28: "28", 40: "40"},
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-4 top-gap",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Seed (optional)", className="control-label"),
                                dbc.Input(
                                    id="seed-input",
                                    type="number",
                                    min=0,
                                    step=1,
                                    placeholder="Same seed = similar result again",
                                    className="seed-input",
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Style Boost", className="control-label"),
                                dcc.Slider(
                                    id="style-boost-slider",
                                    min=0,
                                    max=3,
                                    step=1,
                                    value=2,
                                    marks={0: "0", 1: "1", 2: "2", 3: "3"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Preserve Subject", className="control-label"),
                                dcc.Checklist(
                                    id="preserve-subject-toggle",
                                    options=[{"label": "Keep face and structure closer to source", "value": "on"}],
                                    value=["on"],
                                    className="preserve-toggle",
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-4 top-gap",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Prompt Add-on", className="control-label"),
                                dbc.Textarea(
                                    id="custom-prompt-input",
                                    placeholder="Optional: add details like soft film lighting, detailed eyes, watercolor clouds",
                                    className="prompt-textarea",
                                ),
                            ],
                            md=6,
                        ),
                        dbc.Col(
                            [
                                html.Label("Negative Add-on", className="control-label"),
                                dbc.Textarea(
                                    id="custom-negative-prompt-input",
                                    placeholder="Optional: add terms like ugly, distorted eyes, extra wrinkles, low detail",
                                    className="prompt-textarea",
                                ),
                            ],
                            md=6,
                        ),
                    ],
                    className="g-4 top-gap",
                ),
                html.Div(
                    "Recommended for face preservation: High Detail, Strength 0.25-0.35, Guidance 8.0-9.0, Steps 28-32, Preserve Subject on.",
                    className="tips-box compact-tips",
                ),
                html.Div(PARAMETER_HELP, className="tips-box"),
                html.Div(
                    [
                        dbc.Button("Generate", id="generate-button", className="action-button primary-button"),
                        dbc.Button(
                            "Download",
                            id="download-button",
                            className="action-button secondary-button",
                            disabled=True,
                        ),
                    ],
                    className="button-row",
                ),
                html.Div(
                    [
                        dbc.Progress(id="progress-bar", value=0, label="0%", className="progress-shell", striped=True),
                        html.Div(
                            [
                                html.Span("Elapsed: ", className="time-label"),
                                html.Span("00:00", id="elapsed-text"),
                                html.Span(" | ETA: ", className="time-label"),
                                html.Span("--:--", id="eta-text"),
                            ],
                            className="timer-row",
                        ),
                    ],
                    className="progress-card",
                ),
                html.Div(id="status-message", className="status-text", children="Ready."),
            ],
            className="panel-card controls-card",
        ),
        dcc.Download(id="download-image"),
    ],
    fluid=True,
    className="page-shell",
)


@app.callback(
    Output("source-preview", "children"),
    Input("upload-image", "contents"),
    State("upload-image", "filename"),
)
def preview_uploaded_image(contents: Optional[str], filename: Optional[str]):
    if not contents:
        return "Upload a JPG, PNG, HEIC, or HEIF image to begin."

    return html.Div(
        [
            html.Div(filename or "uploaded-image", className="image-caption"),
            html.Img(src=contents, className="preview-image"),
        ]
    )


@app.callback(
    Output("model-advice-banner", "children"),
    Output("model-advice-banner", "className"),
    Input("model-dropdown", "value"),
    Input("style-dropdown", "value"),
)
def update_model_advice(model_path: Optional[str], style_key: str):
    tone, message = build_model_advice(model_path, style_key)
    return message, f"advice-banner advice-{tone}"


@app.callback(
    Output("job-store", "data"),
    Output("generated-image-store", "data"),
    Output("result-preview", "children"),
    Output("status-message", "children"),
    Output("progress-bar", "value"),
    Output("progress-bar", "label"),
    Output("elapsed-text", "children"),
    Output("eta-text", "children"),
    Output("progress-interval", "disabled"),
    Output("generate-button", "disabled"),
    Output("download-button", "disabled"),
    Input("generate-button", "n_clicks"),
    Input("progress-interval", "n_intervals"),
    State("job-store", "data"),
    State("upload-image", "contents"),
    State("model-dropdown", "value"),
    State("style-dropdown", "value"),
    State("quality-dropdown", "value"),
    State("strength-slider", "value"),
    State("guidance-slider", "value"),
    State("steps-slider", "value"),
    State("seed-input", "value"),
    State("style-boost-slider", "value"),
    State("preserve-subject-toggle", "value"),
    State("custom-prompt-input", "value"),
    State("custom-negative-prompt-input", "value"),
    prevent_initial_call=True,
)
def manage_generation(
    _generate_clicks: int,
    _interval_ticks: int,
    active_job_id: Optional[str],
    uploaded_contents: Optional[str],
    model_path: Optional[str],
    style_key: str,
    quality_key: str,
    strength: float,
    guidance_scale: float,
    steps: int,
    seed: Optional[int],
    style_boost: int,
    preserve_subject_values: list[str],
    custom_prompt: Optional[str],
    custom_negative_prompt: Optional[str],
):
    trigger = callback_context.triggered[0]["prop_id"].split(".")[0]

    if trigger == "generate-button":
        if not model_path:
            return (
                None,
                None,
                "Your stylized image will appear here.",
                f"No local model found. Copy a Diffusers model folder into {MODEL_ROOT}.",
                0,
                "0%",
                "00:00",
                "--:--",
                True,
                False,
                True,
            )

        if not uploaded_contents:
            return (
                None,
                None,
                "Your stylized image will appear here.",
                "Please upload an image first.",
                0,
                "0%",
                "00:00",
                "--:--",
                True,
                False,
                True,
            )

        estimated_total = estimate_total_seconds(int(steps), quality_key)
        job_id = uuid.uuid4().hex
        with job_lock:
            jobs[job_id] = {
                "status": "queued",
                "progress_value": 0,
                "step": 0,
                "total_steps": int(steps) + QUALITY_PRESETS[quality_key]["refinement_steps"],
                "elapsed": 0.0,
                "eta": float(estimated_total),
                "message": "Queued for generation...",
            }

        worker = threading.Thread(
            target=run_generation_job,
            args=(
                job_id,
                model_path,
                uploaded_contents,
                style_key,
                strength,
                guidance_scale,
                int(steps),
                seed,
                quality_key,
                int(style_boost),
                "on" in (preserve_subject_values or []),
                custom_prompt,
                custom_negative_prompt,
            ),
            daemon=True,
        )
        worker.start()

        return (
            job_id,
            None,
            "Generation in progress...",
            f"Starting {QUALITY_PRESETS[quality_key]['label']} render...",
            0,
            "0%",
            "00:00",
            format_seconds(estimated_total),
            False,
            True,
            True,
        )

    if trigger != "progress-interval":
        raise PreventUpdate

    snapshot = job_snapshot(active_job_id)
    if snapshot is None:
        raise PreventUpdate

    progress_value = int(snapshot.get("progress_value", 0))
    label = f"{progress_value}%"
    elapsed = format_seconds(snapshot.get("elapsed"))
    eta = format_seconds(snapshot.get("eta"))
    status = snapshot.get("message", "Working...")
    state = snapshot.get("status")

    if state in {"queued", "running"}:
        return (
            active_job_id,
            dash.no_update,
            "Generation in progress...",
            status,
            progress_value,
            label,
            elapsed,
            eta,
            False,
            True,
            True,
        )

    if state == "completed":
        result_src = snapshot["result_src"]
        return (
            None,
            result_src,
            create_result_markup(snapshot["result_title"], result_src),
            "Generation complete. Download is ready.",
            100,
            "100%",
            elapsed,
            "00:00",
            True,
            False,
            False,
        )

    if state == "error":
        return (
            None,
            None,
            "Your stylized image will appear here.",
            status,
            0,
            "0%",
            elapsed,
            "--:--",
            True,
            False,
            True,
        )

    raise PreventUpdate


@app.callback(
    Output("download-image", "data"),
    Input("download-button", "n_clicks"),
    State("generated-image-store", "data"),
    State("style-dropdown", "value"),
    prevent_initial_call=True,
)
def download_generated_image(_n_clicks: int, image_data: Optional[str], style_key: str):
    if not image_data:
        return dash.no_update
    return download_payload_from_data_url(image_data, f"animeforge-{style_key}.png")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
