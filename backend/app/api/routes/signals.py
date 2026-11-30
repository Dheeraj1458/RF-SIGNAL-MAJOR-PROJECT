from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.security import INFERENCE
from app.data.uploads import FORMAT_SPEC, MAX_BYTES, SignalFormatError, parse_signal_file
from app.dsp.analysis import analyze_frame
from app.schemas.signal import NormalizationName, UploadAnalysis

router = APIRouter()


@router.get("/format")
def upload_format() -> dict:
    """The validated input format for external I/Q uploads."""
    return FORMAT_SPEC


@router.post("/analyze", response_model=UploadAnalysis, dependencies=INFERENCE)
async def analyze_upload(
    file: UploadFile = File(...),
    normalization: NormalizationName = Form("none"),
    psd_nperseg: int = Form(64, ge=8, le=1024),
    spec_nperseg: int = Form(16, ge=4, le=256),
) -> UploadAnalysis:
    """Validate an uploaded I/Q file and return its analysis. The file is not stored."""
    content = await file.read(MAX_BYTES + 1)
    try:
        parsed = parse_signal_file(file.filename or "", content)
    except SignalFormatError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return UploadAnalysis(
        filename=file.filename or "",
        layout=parsed.layout,
        analysis=analyze_frame(parsed.iq, normalization, psd_nperseg, spec_nperseg),
    )
