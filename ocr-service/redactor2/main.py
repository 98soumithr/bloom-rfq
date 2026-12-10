from fastapi import FastAPI, UploadFile
from PIL import Image
import pytesseract
import io

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ocr")
async def ocr(file: UploadFile):
    data = await file.read()
    name = (file.filename or "").lower()

    if name.endswith(".pdf"):
        from pdf2image import convert_from_bytes
        pages = convert_from_bytes(data)
        text = "\n\n".join(
            pytesseract.image_to_string(p, lang="eng+fra") for p in pages
        )
        page_count = len(pages)
    else:
        img = Image.open(io.BytesIO(data))
        text = pytesseract.image_to_string(img, lang="eng+fra")
        page_count = 1

    return {
        "filename": file.filename,
        "pages": page_count,
        "text": text,
    }

from routes_redact import router as redact_router
app.include_router(redact_router)

from routes_redact_v2 import router as redact_v2_router
app.include_router(redact_v2_router)

from routes_rfq import router as rfq_router
app.include_router(rfq_router)

from routes_assets import router as assets_router
app.include_router(assets_router)

from api_redact import router as redactor_router
app.include_router(redactor_router)

from logo_sweep import router as sweep_router
app.include_router(sweep_router)

# --- redaction v2 ---
from redactor2.api import router as redactor2_router
app.include_router(redactor2_router)
