import os

from deepeval.evaluate import evaluate
from deepeval.metrics import GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from services.helper.helper import print_readable_results

load_dotenv()

gemini_model = GeminiModel(
    model="gemini-2.5-flash", api_key=os.getenv("GEMINI_API_KEY"), temperature=0
)
# 미팅 내용을 모두 통합하여 평가 기준을 최종적으로 명시합니다.
GOOD_RESPONSE_CRITERIA = """
## 지침
1. "좋은 답변의 기준"을 참조합니다.
2. 한국어로 답변합니다.

## 좋은 답변의 기준
1. 실행 가능성: 답변은 '바로 따라 할 수 있는 구체적인 행동 단계, 수치, 예시, 도구명'을 포함해야 하며, 조언이 명료하고 정확해야 합니다.
2. 전문성: 답변은 '실무 경험, 직무 지식, 도구·지표·프로세스 등 전문적인 디테일'에 기반한 조언이어야 합니다.
3. 현실성: 답변은 '멘티의 현재 상황, 수준, 조건'을 고려해야 하며, 조언의 'Why, When, 주의점(리스크)' 등 현실적 맥락을 함께 제공해야 합니다.
"""

mentoring_quality_metric = GEval(
    name="멘토 답변 품질 평가",
    criteria=GOOD_RESPONSE_CRITERIA,
    # 멘티의 질문(Input)과 멘토의 답변(Actual Output)을 모두 참조해야 하므로 두 가지를 파라미터로 지정
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.8,  # 총점 6점 중 5점 이상(S등급)에 해당하는 0.83에 근접한 값으로 설정 가능
    model=gemini_model,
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

test_case_success_2 = LLMTestCase(
    input="신규 서비스의 초기 사용자 유입을 늘리고 싶습니다. 어떻게 해야 할까요?",
    actual_output="""
초기 단계라면 대규모 광고보다 검증 중심 전략이 효과적입니다.

1. 핵심 타겟 1개만 정의하세요  
   - 예: 20대 대학생, 생산성 앱에 관심 있는 사용자

2. 유입 채널을 1~2개로 제한하세요  
   - Instagram 릴스 + Reddit 커뮤니티 테스트 추천
   - UTM 링크로 채널별 전환율을 측정하세요.

3. 지표는 CAC보다 Activation Rate에 집중하세요  
   - 가입 후 첫 행동(예: 첫 프로젝트 생성)을 KPI로 설정

Why:  
   - 초기에는 ‘많은 유입’보다 ‘맞는 유입’이 중요합니다.

주의점:  
   - 데이터 없이 채널을 늘리면 비용만 증가합니다.
""",
    expected_output="초기 서비스 상황을 고려한 실행 가능하고 전문적인 마케팅 전략",
)

test_case_fail_2 = LLMTestCase(
    input="신규 서비스의 초기 사용자 유입을 늘리고 싶습니다. 어떻게 해야 할까요?",
    actual_output="""
SNS 마케팅과 광고를 적극적으로 활용하고,
브랜딩을 강화하면 사용자 유입이 증가할 것입니다.
""",
    expected_output="구체적인 실행 전략과 현실적 맥락",
)

test_case_success_3 = LLMTestCase(
    input="비전공자가 데이터 분석을 시작하려면 어떻게 공부해야 하나요?",
    actual_output="""
비전공자라면 다음 순서를 추천합니다.

1. 도구부터 시작하세요 (2~3주)  
   - Excel → Google Sheets → SQL 순으로 접근
   - 복잡한 수학보다 데이터 다루는 감각이 먼저입니다.

2. 실무형 문제로 연습하세요  
   - Kaggle의 ‘Titanic’ 데이터로 EDA 연습
   - 평균, 분산보다 ‘왜 이 지표를 보나’를 설명해보세요.

3. 시각화는 필수입니다  
   - Tableau Public 또는 Python matplotlib 사용

주의점:  
   - 통계를 완벽히 이해하려다 지치기 쉽습니다.
   - 실무에서는 해석과 커뮤니케이션이 더 중요합니다.
""",
    expected_output="비전공자의 현실을 고려한 실행 가능하고 전문적인 학습 가이드",
)

test_case_fail_3 = LLMTestCase(
    input="비전공자가 데이터 분석을 시작하려면 어떻게 공부해야 하나요?",
    actual_output="""
통계와 프로그래밍을 공부하고,
많은 데이터를 분석해보는 것이 좋습니다.
""",
    expected_output="비전공자를 고려한 구체적이고 단계적인 학습 방법",
)

print_readable_results(
    evaluate(
        test_cases=[
            test_case_success_1,
            test_case_fail_1,
            # test_case_success_2,
            # test_case_fail_2,
            # test_case_success_3,
            # test_case_fail_3,
        ],
        metrics=[mentoring_quality_metric],
    )
)
