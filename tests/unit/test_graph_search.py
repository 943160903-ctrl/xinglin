from contexts.medical_qa.domain.services.graph_search import (
    GraphHit,
    GraphSearchResult,
    KnowledgeGraphSearcher,
    extract_keywords,
)


class FakeGraph:
    def __init__(self, rows=None, error=None) -> None:
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def read(self, cypher, parameters=None, *, timeout=None):
        self.calls.append((cypher, dict(parameters or {})))
        if self.error:
            raise self.error
        return self.rows

    def healthcheck(self):
        return True

    def close(self):
        pass


class FakeLLM:
    def __init__(self, output: str = '["乏力"]', error=None) -> None:
        self.output = output
        self.error = error
        self.calls = 0

    def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False):
        self.calls += 1
        if self.error:
            raise self.error
        return self.output

    def healthcheck(self):
        return True


def _row(label="Symptom", name="乏力", count=1, relations=None):
    return {
        "label": label,
        "name": name,
        "hit_count": count,
        "relations": relations or ["has_symptom→慢性疲劳综合征"],
    }


def test_keywords_include_meaningful_ngrams_and_drop_stopwords() -> None:
    keywords = extract_keywords("最近总是很累怎么办")

    assert "总是很累" in keywords
    assert "很累" in keywords
    assert "最近" not in keywords
    assert "总是" not in keywords
    assert "怎么办" not in keywords


def test_keyword_hit_does_not_call_llm() -> None:
    graph = FakeGraph([_row()])
    llm = FakeLLM()

    result = KnowledgeGraphSearcher(graph, llm=llm).search("头晕乏力")

    assert result.hits[0].name == "乏力"
    assert result.hits[0].relations == ("has_symptom→慢性疲劳综合征",)
    assert llm.calls == 0


def test_empty_keyword_result_uses_llm_normalized_names() -> None:
    # 第一次关键词查询为空，第二次用 LLM 规范化后的名称查询。
    class TwoStepGraph(FakeGraph):
        def read(self, cypher, parameters=None, *, timeout=None):
            self.calls.append((cypher, dict(parameters or {})))
            if self.calls[-1][1]["keywords"] == ["乏力", "疲劳"]:
                return [_row(name="乏力")]
            return []

    graph = TwoStepGraph()
    searcher = KnowledgeGraphSearcher(graph, llm=FakeLLM('["乏力", "疲劳"]'))

    result = searcher.search("最近总是很累")

    assert result.hits[0].name == "乏力"
    assert len(graph.calls) == 2
    assert graph.calls[1][1]["keywords"] == ["乏力", "疲劳"]


def test_llm_failure_returns_empty_result() -> None:
    graph = FakeGraph()

    result = KnowledgeGraphSearcher(
        graph, llm=FakeLLM(error=RuntimeError("down"))
    ).search("最近总是很累")

    assert result.is_empty


def test_invalid_llm_json_returns_empty_result() -> None:
    result = KnowledgeGraphSearcher(
        FakeGraph(), llm=FakeLLM("不是 JSON")
    ).search("最近总是很累")

    assert result.is_empty


def test_graph_failure_is_swallowed() -> None:
    result = KnowledgeGraphSearcher(
        FakeGraph(error=RuntimeError("down")), llm=FakeLLM()
    ).search("头晕乏力")

    assert result.is_empty


def test_format_lists_hits_and_relations() -> None:
    text = KnowledgeGraphSearcher.format(
        GraphSearchResult(
            hits=(
                GraphHit("Symptom", "乏力", 2, ("has_symptom→慢性疲劳综合征",)),
                GraphHit("Disease", "感冒", 1, ()),
            )
        )
    )

    assert "【Symptom】乏力：has_symptom→慢性疲劳综合征" in text
    assert "【Disease】感冒" in text
