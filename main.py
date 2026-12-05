
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import numpy as np
import joblib

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

model = joblib.load("crop_model.pkl")


# -----------------------------
# Login
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={}
    )


@app.post("/login")
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == "admin" and password == "admin123":
        return RedirectResponse(url="/dashboard", status_code=303)

    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": "Invalid login"}
    )


# -----------------------------
# Dashboard
# -----------------------------
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={}
    )


@app.get("/logout")
def logout():
    return RedirectResponse(url="/")


# -----------------------------
# Soil Health
# -----------------------------
def soil_health(N, P, K, ph):
    if 40 <= N <= 100 and 40 <= P <= 100 and 40 <= K <= 100 and 6 <= ph <= 7.5:
        return "Good Soil Health 🌱"
    elif 20 <= N <= 120 and 20 <= P <= 120 and 20 <= K <= 120:
        return "Moderate Soil Health ⚠️"
    else:
        return "Poor Soil Health ❌"


# -----------------------------
# Fertilizer Suggestion
# -----------------------------
def crop_suggestion(crop, N, P, K):
    suggestions = []

    if N < 40:
        suggestions.append("Increase Nitrogen (Urea)")
    if P < 40:
        suggestions.append("Increase Phosphorus (DAP)")
    if K < 40:
        suggestions.append("Increase Potassium (MOP)")

    crop = crop.lower()

    if crop == "rice":
        suggestions.append("Maintain water levels 🌾")
    elif crop == "wheat":
        suggestions.append("Cool climate preferred 🌿")
    elif crop == "maize":
        suggestions.append("Balanced fertilizers needed 🌽")
    elif crop == "cotton":
        suggestions.append("Needs high potassium 🌼")
    elif crop == "coffee":
        suggestions.append("Needs shade and organic matter ☕")

    if not suggestions:
        return "Soil is well balanced ✅"

    return ", ".join(suggestions)


# -----------------------------
# Prediction
# -----------------------------
@app.post("/predict", response_class=HTMLResponse)
def predict_crop(
    request: Request,
    N: int = Form(...),
    P: int = Form(...),
    K: int = Form(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    ph: float = Form(...),
    rainfall: float = Form(...)
):

    if N <= 0 or P <= 0 or K <= 0:
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={"error": "Enter valid values"}
        )

    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

    probabilities = model.predict_proba(input_data)[0]
    crops = model.classes_

    top_indices = np.argsort(probabilities)[-3:][::-1]

    top_crops = []
    for i in top_indices:
        crop_name = crops[i]

        top_crops.append({
            "name": crop_name,
            "confidence": round(probabilities[i] * 100, 2),
            "tip": crop_suggestion(crop_name, N, P, K)
        })

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "top_crops": top_crops,
            "soil": soil_health(N, P, K, ph),
            "N": N,
            "P": P,
            "K": K,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }
    )


# -----------------------------
# Select Crop
# -----------------------------
@app.post("/select_crop", response_class=HTMLResponse)
def select_crop(
    request: Request,
    crop: str = Form(...),

    N: int = Form(None),
    P: int = Form(None),
    K: int = Form(None),
    temperature: float = Form(None),
    humidity: float = Form(None),
    ph: float = Form(None),
    rainfall: float = Form(None),
):
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "selected_crop": crop,
            "N": N,
            "P": P,
            "K": K,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }
    )
