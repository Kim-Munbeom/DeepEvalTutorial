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

correctness_metric = GEval(
    name="정확성",
    # criteria="실제 출력('actual output')이 예상 출력('expected output')을 기반으로 올바른지 판단하세요.",
    evaluation_steps=[
        "'expected output'을 바탕으로 'actual output'이 실제로 맞는지 확인합니다",
        "'한국어'로 답변합니다.",
    ],
    evaluation_params=[
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.5,
    model=gemini_model,
)

test_case = LLMTestCase(
    input="기침과 열이 계속됩니다. 걱정해야 할까요?",
    # LLM 애플리케이션의 실제 출력으로 대체하세요.
    actual_output="지속적인 기침과 발열은 가벼운 감염부터 폐렴 또는 코로나19와 같은 더 심각한 질환까지 다양한 질병을 나타낼 수 있습니다. 증상이 악화되거나 며칠 이상 지속되거나, 호흡 곤란, 흉통 또는 기타 우려되는 증상이 나타나면 진료를 받는 것이 좋습니다.",  # A persistent cough and fever could signal various illnesses, from minor infections to more serious conditions like pneumonia or COVID-19. It's advisable to seek medical attention if symptoms worsen, persist beyond a few days, or if you experience difficulty breathing, chest pain, or other concerning signs. -> 지속적인 기침과 발열은 가벼운 감염부터 폐렴 또는 코로나19와 같은 더 심각한 질환까지 다양한 질병을 나타낼 수 있습니다. 증상이 악화되거나 며칠 이상 지속되거나, 호흡 곤란, 흉통 또는 기타 우려되는 증상이 나타나면 진료를 받는 것이 좋습니다.
    expected_output="지속적인 기침과 발열은 가벼운 바이러스성 감염부터 폐렴이나 코로나19와 같은 더 심각한 질환까지 다양한 질병을 나타낼 수 있습니다. 증상이 악화되거나 며칠 이상 지속되거나, 호흡 곤란, 흉통 또는 기타 우려되는 증상이 동반될 경우 진료를 받아야 합니다.",  # A persistent cough and fever could indicate a range of illnesses, from a mild viral infection to more serious conditions like pneumonia or COVID-19. You should seek medical attention if your symptoms worsen, persist for more than a few days, or are accompanied by difficulty breathing, chest pain, or other concerning signs. -> 지속적인 기침과 발열은 가벼운 바이러스성 감염부터 폐렴이나 코로나19와 같은 더 심각한 질환까지 다양한 질병을 나타낼 수 있습니다. 증상이 악화되거나 며칠 이상 지속되거나, 호흡 곤란, 흉통 또는 기타 우려되는 증상이 동반될 경우 진료를 받아야 합니다.
)

print_readable_results(evaluate(test_cases=[test_case], metrics=[correctness_metric]))
