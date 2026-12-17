from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/research", tags=["研究人员工作台"])


def _not_ready() -> None:
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="该接口尚未接入")


@router.get("/dashboard")
async def dashboard():
    _not_ready()


@router.post("/agent/chat/stream")
async def research_chat_stream():
    _not_ready()


@router.post("/documents/search")
async def document_search():
    _not_ready()


@router.post("/viewpoint-comparisons")
async def create_viewpoint_comparison():
    _not_ready()


@router.get("/viewpoint-comparisons/{task_id}")
async def get_viewpoint_comparison(task_id: str):
    _not_ready()


@router.post("/projects")
async def create_project():
    _not_ready()


@router.post("/exports")
async def create_export():
    _not_ready()
