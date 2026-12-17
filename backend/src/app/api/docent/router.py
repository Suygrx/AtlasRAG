from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/docent", tags=["讲解员工作台"])


def _not_ready() -> None:
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="该接口尚未接入")


@router.get("/dashboard")
async def dashboard():
    _not_ready()


@router.get("/items/search")
async def items_search(q: str, type: str = None, page: int = 1, page_size: int = 20):
    _not_ready()


@router.get("/items/{entity_id}")
async def item_detail(entity_id: str):
    _not_ready()


@router.post("/explanations/outline")
async def generate_outline():
    _not_ready()


@router.post("/explanations/generate")
async def generate_explanation():
    _not_ready()


@router.post("/explanation-plans")
async def save_plan():
    _not_ready()


@router.get("/explanation-plans")
async def list_plans(page: int = 1, page_size: int = 20):
    _not_ready()


@router.post("/exports")
async def create_export():
    _not_ready()
