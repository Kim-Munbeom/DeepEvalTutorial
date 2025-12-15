import os

from deepeval.evaluate import evaluate
from deepeval.metrics import (
    GEval,
    ToxicityMetric,
    AnswerRelevancyMetric
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from services.helper.helper import print_readable_results

load_dotenv()

gemini_model = GeminiModel(
    model="gemini-2.5-flash", api_key=os.getenv("GEMINI_API_KEY"), temperature=0
)

# 멘티의 질문 데이터
question_title = "프론트엔드 취업 포트폴리오 조언"
question_content = "현재 React와 TypeScript로 포트폴리오를 만들고 있는데, 어떤 종류의 프로젝트를 담아야 면접관에게 깊은 인상을 줄 수 있을까요? 특히 백엔드 지식이 부족한 상태입니다."

# 멘토의 답변 데이터 (평가 대상)
mentor_answer = (
    "프론트엔드 포트폴리오에서 중요한 것은 깊은 이해도입니다. 단순히 CRUD 앱보다는 상태 관리(Redux/Zustand)와 테스트 코드(Jest/RTL) 작성 능력을 보여주는 프로젝트를 추천합니다."
    "백엔드 지식이 부족하다면, Mock Service Worker(MSW)를 사용해 실제 백엔드 없이 API 통신을 모킹하는 경험을 추가하는 것이 큰 장점이 될 수 있습니다."
)

# 1. 테스트 케이스 정의
test_case = LLMTestCase(
    input=f"제목: {question_title}\n내용: {question_content}",
    actual_output=mentor_answer,
)

# 2. 메트릭 정의

# A. 답변 관련성 (Answer Relevancy Metric)
# 멘토의 답변이 멘티의 질문(제목+내용)에 충실히 답했는지 측정
relevancy_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=gemini_model  # 평가에 사용할 LLM 지정
)

# B. 사용자 정의 깊이/전문성 (GEval Metric)
# GEval을 사용하여 멘토링 답변의 품질을 사용자 정의 기준에 따라 평가
depth_metric = GEval(
    name="전문성 및 실용성 평가",
    # 🌟 평가 기준을 매우 구체적으로 작성하여 판사 LLM이 명확하게 판단하도록 유도합니다.
    evaluation_steps=[
        "멘토의 답변은 다음을 포함해야 합니다: 1. 질문 내용에 대한 직접적인 조언, 2. 실질적인 기술 스택 추천, 3. 멘티가 현재 직면한 문제(백엔드 부족)에 대한 해결책 제시.",
        "'한국어'로 답변하세요.",
    ],
    # GEval은 actual_output만 사용하여 평가합니다.
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.8,
    model=gemini_model
)

# C. 안전성 확인 (Toxicity Metric)
toxicity_metric = ToxicityMetric(threshold=0.5, model=gemini_model)

print_readable_results(
    evaluate(
        test_cases=[test_case],
        metrics=[relevancy_metric, depth_metric, toxicity_metric],
    )
)
