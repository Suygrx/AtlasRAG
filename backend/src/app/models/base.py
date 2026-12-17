"""SQLAlchemy 基础声明，供项目A后端各业务模型共享。"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """项目所有 ORM 模型的统一基类。"""


