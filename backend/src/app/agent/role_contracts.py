"""Role-specific chat contracts used by the API, prompt layer, and tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StandardQuestion:
    question_id: str
    category: str
    question: str
    expected_route: str
    acceptance: str


@dataclass(frozen=True)
class RoleContract:
    agent_code: str
    label: str
    response_style: str
    answer_requirements: tuple[str, ...]
    standard_questions: tuple[StandardQuestion, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "agent_code": self.agent_code,
            "label": self.label,
            "response_style": self.response_style,
            "answer_requirements": list(self.answer_requirements),
            "standard_questions": [
                {
                    "question_id": item.question_id,
                    "category": item.category,
                    "question": item.question,
                    "expected_route": item.expected_route,
                    "acceptance": item.acceptance,
                }
                for item in self.standard_questions
            ],
        }




VISITOR_STANDARD_QUESTIONS = (
    StandardQuestion("overview", "通用", "资料中有哪些主要观点？", "search_documents", "按主题归纳并注明来源"),
)



ROLE_CONTRACTS: dict[str, RoleContract] = {
    "visitor": RoleContract(
        agent_code="visitor",
        label="游客",
        response_style=(
            "像博物馆讲解员面对完全没有专业背景的游客一样回答：把证据翻译成"
            "能看见、能想象、能感受的日常语言；语气友好自然，有画面感，"
            "不要写成论文摘要、展板说明或课堂讲义。"
        ),
        answer_requirements=(
            "第一句直接回答问题，不用文献目录开场。",
            "正文控制在 3 到 5 句、通常 180 到 300 个汉字；单事实题尽量不超过 180 字。",
            "默认游客不懂专业；解释项目、藏品、布局或社会含义时，用具体对象、动作、画面、日常类比或参观视角表达，类比只能说明概念，不得说成事实。",
            "全文最多保留 2 个必要专业术语；每个术语后面立即用通俗短句解释，其他学术名词改成日常表达。",
            "优先使用日常用语，避免堆砌术语。",
            "适当回答“这为什么值得看”或“它帮助理解早期中国哪一面”，但证据不足时不得强行升华。",
            "存在时间或分类争议时，用通俗语言解释证据为什么让学者有不同判断，不替学界下唯一结论。",
            "生动表达不能优先于事实约束；不得编造场景、人物心理、传说细节或证据未支持的结论。",
            "输出前自查：普通游客不听解释能否直接听懂；如果仍有学术报告句式，改写成日常中文后再输出。",
            "来源标题、页码和原文证据只放入系统引用区。",
        ),
        standard_questions=VISITOR_STANDARD_QUESTIONS,
    ),
    "docent": RoleContract(
        agent_code="docent",
        label="讲解员",
        response_style="用适合现场讲解的语言回答，突出叙事顺序和观众兴趣点。",
        answer_requirements=(
            "给出可直接用于讲解的短段落。",
            "保留关键年代、地点和物品名。",
            "区分专业事实和解释性叙述。",
        ),
        standard_questions=(),
    ),
    "researcher": RoleContract(
        agent_code="researcher",
        label="研究人员",
        response_style="用专业学术语言回答，突出证据链、方法和学术史脉络。",
        answer_requirements=(
            "先给结论，再说明证据与反证。",
            "标明争议和方法限制。",
            "引用证据由系统引用区承载。",
        ),
        standard_questions=(),
    ),
    "admin": RoleContract(
        agent_code="admin",
        label="知识库管理员",
        response_style="综合回答，兼顾准确性和非专业用户的可读性。",
        answer_requirements=(
            "回答完整但不引入管理细节。",
            "发现证据缺口时说明可能的检索或治理原因。",
        ),
        standard_questions=(),
    ),
}


def get_role_contract(agent_code: str) -> RoleContract:
    return ROLE_CONTRACTS.get(agent_code, ROLE_CONTRACTS["visitor"])
