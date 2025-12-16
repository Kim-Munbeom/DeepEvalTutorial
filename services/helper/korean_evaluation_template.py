import textwrap

from deepeval.metrics.g_eval import GEvalTemplate


class KoreanEvaluationTemplate(GEvalTemplate):

    def generate_evaluation_steps(parameters: str, criteria: str):
        return textwrap.dedent(
            f"""아래 평가 기준은 {parameters}를 어떻게 판단해야 하는지를 설명합니다.
이 기준에 따라 3~4개의 간결한 평가 단계를 생성하세요.
각 단계에서는 {parameters}를 서로 연관 지어 비교·평가하는 방법이 명확하게 드러나야 합니다.

# 평가 기준:
{criteria}

# 중요:
- 한국어를 사용하세요.
- "steps" 키를 문자열 목록으로 사용하여 JSON 형식으로만 반환해 주세요. 단어나 설명은 필요하지 않습니다.

# JSON 예시:
{{
    "steps": <문자열_리스트>
}}

JSON:
"""
        )
