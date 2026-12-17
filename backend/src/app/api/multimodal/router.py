from fastapi import APIRouter, File, HTTPException, UploadFile, status

router = APIRouter(prefix="/multimodal", tags=["图文检索"])


def _not_ready() -> None:
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="该接口尚未接入")


@router.post("/image-search")
async def image_search(file: UploadFile = File(...), top_k: int = 10):
    _not_ready()


@router.get("/text-to-image")
async def text_to_image(q: str, top_k: int = 10):
    _not_ready()
