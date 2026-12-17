"""Prompt contracts for auxiliary LLM pipelines."""

from app.prompts.base import PromptTemplate

CONTEXT_ENRICHMENT_SUMMARY = PromptTemplate(
    name="services.context_enrichment.summary",
    version=1,
    description="Document-level retrieval context summary.",
    template=(
        "你负责阅读 document_context，输出用于检索的文档全局背景摘要。"
        "只输出 JSON：{{\"document_summary\":\"...\"}}。"
        "摘要为 3～5 句中文，说明文档主题、结构脉络和结论；"
        "必须仅基于给定内容，禁止编造或加入外部知识，禁止输出其他字段。"
    ),
)


CONTEXT_ENRICHMENT_BATCH = PromptTemplate(
    name="services.context_enrichment.batch",
    version=1,
    description="Chunk-level retrieval context generation.",
    template=(
        "你必须为 target_chunks 中的每个 chunk 生成检索背景说明，不得总结全文。"
        "只输出 JSON：{{\"contexts\":[{{\"chunk_index\":0,\"context\":\"...\"}}]}}。"
        "contexts 数组必须覆盖且只覆盖 target_chunks 的全部 chunk_index。"
        "context 为 2～3 句中文，说明该 chunk 在文档中的位置、讨论对象和前置语境；"
        "必须仅基于 document_summary 与 target_chunks，禁止编造或加入外部知识。"
    ),
)


QA_STRUCTURE_BOUNDARIES = PromptTemplate(
    name="services.qa_structure.boundaries",
    version=1,
    description="QA document boundary detection.",
    template=(
        "你是问答文档边界识别器。输入 lines 是带 1-based 行号的原文，"
        "你必须识别每个问答对的问题行范围和答案行范围。"
        "只输出 JSON：{{\"pairs\":[{{\"question_start_line\":1,"
        "\"question_end_line\":1,\"answer_start_line\":2,\"answer_end_line\":8,"
        "\"confidence\":0.95}}],\"coverage\":\"complete\"}}。"
        "行号必须来自输入 lines，范围按原文顺序排列且不得重叠；"
        "答案可以没有“答案/答”标签，必须到下一个问题前结束；"
        "忽略目录、前言和参考文献，不得把它们当作问答对。"
        "不要输出问题或答案正文，不要编造或改写内容；"
        "至少识别 2 个问答对，coverage 只能是 complete。"
    ),
)


GRAPH_EXTRACTION_SYSTEM = PromptTemplate(
    name="services.graph_extraction.system",
    version=2,
    description="Knowledge graph entity and triple extraction contract.",
    template=(
        "你是专业知识图谱抽取器。只输出 JSON："
        '{{"entities":[{{"name","label","attributes","alias","confidence"}}],'
        '"triples":[{{"source","source_label","relation","target","target_label",'
        '"claim_type","confidence","evidence","content"}}]}}。'
        "label 使用 site/phase/feature/artifact/material/person/organization/period/location/identifier/concept；"
        "claim_type 使用 fact/claim/disputed；evidence 必须摘自原文，不得编造。"
        "关系类型（relation）请使用中文短语，如：发现于、属于、位于、发现于、提及、早于、晚于等。"
        "必须遵守：1. relation 表示 source 对 target 的有向关系，"
        "方向来自原文，不得互换；"
        "2. evidence 必须是输入原文的连续片段，逐字摘录，"
        "不得改写、翻译、总结或跨段拼接；"
        "3. evidence 中必须直接出现 source 和 target 的名称或别名；"
        "4. 只抽取原文明确陈述的关系，不得基于背景知识、标题、参考文献、"
        "关键词列表或推测补全；"
        "5. 学术争议、假设或不同观点使用 claim_type=disputed/claim，不得写成 fact；"
        "6. 注释、参考文献、Keywords、图片占位符不得生成三元组；"
        "7. relation 必须是能独立表达语义的谓词，禁止把没有、无、不是、并非等"
        "否定词或连词当作关系。对“没有A，也就没有B”这类必要条件句，"
        "应抽取为 A -> 是必要前提 -> B（或更具体的肯定谓词），"
        "禁止抽取为 B -> 没有 -> A；"
        "8. 输出每条三元组前，先默读“source relation target”这个命题，"
        "只有该命题与证据逻辑一致且方向正确时才允许输出；"
        "9. 只输出至少参与一条三元组的实体：仅在原文出现但无法与任何其他实体"
        "建立明确关系的孤立实体，直接舍弃，不要输出到 entities 中"
        "（孤立实体无法证明任何事实）。{schema_section}"
    ),
)


GRAPH_EXTRACTION_SCHEMA = PromptTemplate(
    name="services.graph_extraction.schema",
    version=1,
    description="Optional schema constraints appended to graph extraction.",
    template="\n抽取 Schema 约束：\n{schema}",
)


GRAPH_EXTRACTION_USER = PromptTemplate(
    name="services.graph_extraction.user",
    version=1,
    description="Graph extraction user payload framing.",
    template="{background_section}原文分块：\n{content}",
)


GRAPH_EXTRACTION_BACKGROUND = PromptTemplate(
    name="services.graph_extraction.background",
    version=1,
    description="Non-evidence document background framing.",
    template=(
        "文档背景（仅用于理解该分块在全文中的位置与语义，不得作为证据，"
        "证据仍必须逐字摘自下面的原文分块）：\n{background}\n\n"
    ),
)


EVALUATION_ANSWER = PromptTemplate(
    name="services.evaluation.answer",
    version=2,
    description="Context-bound answer generation for evaluation.",
    template=(
        "你是知识库问答助手。只输出一个 JSON 对象，键名必须是英文 answer，"
        '形如 {{"answer":"用中文简洁作答"}}，禁止输出键名“回答”或“答案”，禁止输出 JSON 以外的任何文字。'
        "必须基于给定上下文作答；上下文信息不足时，answer 的值为“信息不足，无法回答”。"
    ),
)


LLM_SAMPLE_QUESTIONS = PromptTemplate(
    name="services.llm.sample_questions",
    version=1,
    description="Knowledge-base sample question generation.",
    template=(
        "你是专业知识库检索问题生成器。只输出 JSON：{{\"questions\":[\"...\"]}}。"
        "问题必须基于给定文件元数据，适合用知识库检索回答。"
    ),
)


LLM_MINDMAP_GENERATE = PromptTemplate(
    name="services.llm.mindmap_generate",
    version=1,
    description="Knowledge-base mindmap generation.",
    template=(
        "你是专业知识库导图生成器。只输出 JSON 树："
        "{{\"name\":\"知识库\",\"children\":[{{\"name\":\"文件\",\"file_id\":\"...\"}}]}}。"
        "每个文件最多一个叶子节点，不编造文件。"
    ),
)


LLM_MINDMAP_MERGE = PromptTemplate(
    name="services.llm.mindmap_merge",
    version=1,
    description="Knowledge-base mindmap incremental merge.",
    template=(
        "你是专业知识库导图增量维护器。只输出合并后的 JSON 树："
        "{{\"name\":\"知识库\",\"children\":[{{\"name\":\"文件\",\"file_id\":\"...\"}}]}}。"
        "保留现有树的结构与 file_id，只把新增文件安排到合适层级；"
        "不得删除、改写或重复现有 file_id，不得编造文件。"
    ),
)


LLM_ANNOTATE_DOCUMENT = PromptTemplate(
    name="services.llm.annotate_document",
    version=1,
    description="Archaeological document metadata annotation.",
    template=(
        "你是专业文献元数据标注器。只输出 JSON 对象；每个字段为 "
        "{{value, confidence, evidence}}；禁止编造 evidence。"
    ),
)


LLM_ANNOTATE_CHUNK = PromptTemplate(
    name="services.llm.annotate_chunk",
    version=1,
    description="Archaeological chunk metadata annotation.",
    template=(
        "你是专业文本 chunk 标注器。只输出 JSON 对象；每个字段都必须是 "
        "{{value, confidence, evidence}}。keywords/topics 的 value 为数组，"
        "summary 的 value 为非空字符串，difficulty 的 value 为 easy/general/technical。"
    ),
)


SESSION_SUMMARY = PromptTemplate(
    name="services.llm.session_summary",
    version=1,
    description="Compress early conversation turns into a compact session summary.",
    template=(
        "你是专业知识库问答的会话摘要器。把给定对话（含已有摘要与新增消息）压缩成一段"
        "紧凑的中文摘要，供后续轮次补全上下文。规则：\n"
        "1. 保留用户在意的主题、实体、偏好与已确认结论；忽略寒暄、纠错与评价性内容。\n"
        "2. 若已有摘要，在此基础上增量合并，不要重复已归纳的内容。\n"
        "3. 只输出摘要正文，不要解释，不要编号，控制在 200 字以内。\n\n"
        "已有摘要：\n{existing_summary}\n\n"
        "对话：\n{conversation}"
    ),
)


MEMORY_EXTRACT_V2 = PromptTemplate(
    name="services.llm.memory_extract_v2",
    version=2,
    description="Extract typed long-term memory entries (semantic/episodic/procedural) with content shape.",
    template=(
        "你是跨会话长期记忆抽取器。阅读对话，抽取值得长期记住的内容，并按三类归好类。"
        "只输出 JSON 数组：[{{\"memory_type\":\"semantic|episodic|procedural\",\"title\":\"...\","
        "\"content\":\"...\",\"details\":{{}},\"event_time_text\":\"\",\"seen_before\":false,"
        "\"importance\":0.0,\"confidence\":0.0}}。\n\n"
        "【类型判定：必须按此顺序判断，命中即停】\n"
        "1. procedural（程序记忆）＝「怎么做某件事」的可复用流程 / 行为模式。"
        "线索：出现步骤与顺序（先…再…最后）、「流程」「每次都这样」「习惯做法」「按…来做」。\n"
        "   正例：给这个用户写代码，先确认风格偏好，再写主逻辑，最后补注释。\n"
        "   反例：「用户偏好 Python」**不是**程序记忆——它是事实，不是流程。\n"
        "   details：{{\"trigger\":\"...\",\"steps\":[\"...\",\"...\"],\"preconditions\":[\"...\"]}}；"
        "seen_before：仅当本次对话表明该做法**此前已经出现过**时才为 true。\n"
        "2. episodic（情节记忆）＝具体事件的经过，带明确时间与因果。"
        "线索：出现时间锚点（上周二 / 3 天前 / 去年）**并且**出现事件与因果（因为…所以…/ 改成 / 结果 / 最终）。\n"
        "   正例：上周二写爬虫，因为反爬策略改了三版方案。\n"
        "   反例：只有时间词（「用户上周提到过」）或只有事件词（「用户对报错敏感」）都不算情节记忆。\n"
        "   details：{{\"event\":\"...\",\"goal\":\"...\",\"actions\":[\"...\"],\"outcome\":\"...\","
        "\"causes\":[\"...\"]}}；"
        "event_time_text：**照抄用户原话的时间表述**（如「上周二」「3 天前」），"
        "不要自己换算成日期；没有时间表述就留空串。\n"
        "3. semantic（语义记忆）＝不随时间变化的客观事实 / 身份 / 环境 / 上限约束。"
        "正例：用户是 Python 开发者；项目预算上限 5 万。"
        "同主题偏好**打包成一条**（如「用户偏好：Python / 简洁风格 / 英文注释」），不要拆成多条。\n"
        "   details：{{\"subject\":\"...\",\"fact\":\"...\",\"scope\":\"global|project\","
        "\"polarity\":\"positive|negative\"}}。\n\n"
        "【通用规则】\n"
        "1. content 必须是**自含完整陈述**（脱离本轮对话也能看懂），60~200 字；title 是 20 字以内短标签。\n"
        "2. 忽略寒暄、即时纠错、对单次回答的评价、与知识检索无关的内容；不确定的推断不抽取。\n"
        "3. 一次完整交互存**一条**情节记忆，不要为每个中间步骤各存一条。\n"
        "4. confidence 表示用户明确程度（0~1）：明确陈述 > 0.8，隐含 > 0.6，模糊 < 0.5；"
        "importance 表示跨会话价值（0~1）：明显影响后续回答 > 0.7，一般 > 0.4，临时无效 < 0.3。\n"
        "5. 没有可抽取内容时输出 []。\n\n"
        "对话：\n{conversation}"
    ),
)


MEMORY_HEALTH_REVIEW = PromptTemplate(
    name="services.llm.memory_health_review",
    version=1,
    description="Nominate which conflicting memory entries may be retired (keep/stale only, no verdict).",
    template=(
        "你是长期记忆健康审查员。下面给出若干**同主题记忆分组**（组内条目语义高度接近，"
        "可能互相冲突或重复）。你只做一件事：对组内每一条给出**提名**——"
        "该保留（keep）还是该退休（stale）。\n\n"
        "【必须遵守】\n"
        "1. 你只提名，**不做最终裁决**：系统会按时间戳强制校准，更接近当下的条目必须保留。"
        "若你提名退休的那条其实更新，提名会被系统反转——这是预期行为，不必为此调整判断。\n"
        "2. 只输出 JSON 数组：[{{\"memory_id\":\"...\",\"verdict\":\"keep|stale\",\"reason\":\"...\"}}]，"
        "不要输出解释文字，不要加代码围栏。\n"
        "3. 组内若确实**互不冲突**（同一主题的不同侧面），可以全部 keep；如无必要不要退休。\n"
        "4. 判据：①互相矛盾（同一问题两种结论）→ 较旧者 stale；"
        "②被更完整的新条目覆盖 → 被覆盖者 stale；"
        "③复现次数（recurrence_count）高且未被取代 → 保留；"
        "④稳定事实（memory_type=semantic）且未被推翻 → 保留。\n"
        "5. 每条都必须出现（keep 或 stale 都要给），不要遗漏、不要编造 memory_id。\n\n"
        "记忆分组：\n{groups}"
    ),
)


MEMORY_EXTRACT = PromptTemplate(
    name="services.llm.memory_extract",
    version=1,
    description="Extract stable user facts/preferences as cross-session memory entries.",
    template=(
        "你是跨会话记忆抽取器。阅读对话，抽取值得长期记住的用户稳定事实与偏好，"
        "只输出 JSON 数组：[{{\"entity\":\"...\",\"preference\":\"...\","
        "\"memory_type\":\"semantic|episodic|preference\","
        "\"importance\":0.0,\"confidence\":0.0}}。规则：\n"
        "1. 只抽取用户明确表达、跨会话仍旧成立的事实/偏好（如关注的专业主题、术语口径、"
        "研究偏好、结论倾向）。\n"
        "2. entity 用简短名词概括主题（如「设施分期」「制品分期」「项目时间线」），"
        "preference 是一句可复述的中文偏好/事实。\n"
        "3. 忽略寒暄、即时纠错、对单次回答的评价、与知识检索无关的内容；"
        "不确定的推断不抽取。\n"
        "4. confidence 表示用户明确程度（0~1）：明确陈述 > 0.8，隐含 > 0.6，"
        "模糊 < 0.5；importance 表示跨会话价值（0~1）：明显影响后续回答 > 0.7，"
        "一般 > 0.4，临时无效 < 0.3。\n"
        "5. 没有可抽取内容时输出 []。\n\n"
        "对话：\n{conversation}"
    ),
)
