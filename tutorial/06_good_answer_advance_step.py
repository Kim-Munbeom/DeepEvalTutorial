import os

from deepeval.evaluate import evaluate
from deepeval.metrics import GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from services.helper.helper import print_readable_results
from services.helper.korean_evaluation_template import KoreanEvaluationTemplate


load_dotenv()

gemini_model = GeminiModel(
    model="gemini-2.5-flash", api_key=os.getenv("GEMINI_API_KEY"), temperature=0.3
)

viability_metric = GEval(
    name="실행 가능성",
    evaluation_steps=[
        "답변은 '바로 따라 할 수 있는 구체적인 행동 단계, 수치, 예시, 도구명'을 포함해야 하며, 조언이 명료하고 정확해야 합니다.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.8,
    model=gemini_model,
    evaluation_template=KoreanEvaluationTemplate,
)

professionalism_metric = GEval(
    name="전문성",
    evaluation_steps=[
        "답변은 '실무 경험, 직무 지식, 도구·지표·프로세스 등 전문적인 디테일'에 기반한 조언이어야 합니다.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.8,
    model=gemini_model,
    evaluation_template=KoreanEvaluationTemplate,
)

reality_metric = GEval(
    name="현실성",
    evaluation_steps=[
        "답변은 '멘티의 현재 상황, 수준, 조건'을 고려해야 하며, 조언의 'Why, When, 주의점(리스크)' 등 현실적 맥락을 함께 제공해야 합니다.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.8,
    model=gemini_model,
    evaluation_template=KoreanEvaluationTemplate,
)

test_case_success_1 = LLMTestCase(
    input="주니어 백엔드 개발자가 실력을 빠르게 키우려면 어떻게 해야 하나요?",
    actual_output="""
현재 주니어 백엔드라면 다음 3단계를 추천합니다.

1. 기술 스택을 제한하세요  
   - Spring Boot + JPA + MySQL 조합으로 1~2개월 집중하세요.
   - 새로운 기술을 늘리기보다, 트랜잭션 처리·N+1 문제를 직접 겪는 것이 중요합니다.

2. 실무형 프로젝트를 하세요  
   - 로그인/권한/페이징/에러 처리까지 포함한 CRUD API를 직접 만드세요.
   - Postman으로 API 테스트 후 Swagger 문서화까지 해보세요.

3. 코드 리뷰를 받으세요  
   - 회사에 리뷰 문화가 없다면 GitHub PR 기반으로 지인이나 커뮤니티를 활용하세요.

주의할 점:  
   - 강의만 반복 수강하는 것은 성장이 느립니다.
   - 배운 내용을 반드시 코드로 남기세요.

이 방법은 실무에서 바로 쓰이는 역량을 빠르게 쌓는 데 효과적입니다.
""",
    expected_output="실행 가능하고, 전문적이며, 주니어 상황을 고려한 현실적인 성장 전략",
)

test_case_fail_1 = LLMTestCase(
    input="주니어 백엔드 개발자가 실력을 빠르게 키우려면 어떻게 해야 하나요?",
    actual_output="""
열심히 공부하고 다양한 기술을 많이 배우는 것이 중요합니다.
꾸준히 노력하면 실력이 늘 것입니다.
""",
    expected_output="구체적이고 실행 가능한 조언",
)

print_readable_results(
    evaluate(
        test_cases=[
            test_case_success_1,
            test_case_fail_1,
        ],
        metrics=[
            viability_metric,
            professionalism_metric,
            reality_metric,
        ],
    )
)
