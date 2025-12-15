def print_readable_results(evaluation_result):
    """DeepEval의 EvaluationResult에서 핵심 정보를 추출하여 출력합니다."""

    print("\n--- 📊 DeepEval 평가 결과 요약 ---")

    # EvaluationResult는 test_results 리스트를 가지고 있습니다.
    for i, test_result in enumerate(evaluation_result.test_results):
        print(f"\n## ➡️ 테스트 케이스 {i + 1}: {test_result.name}")
        print(
            f"**✅ 테스트 성공 여부 (Overall):** {'성공 (Success)' if test_result.success else '실패 (Failure)'}"
        )

        print("\n### 입력/출력 정보")
        print(f"* **Input:** {test_result.input}")
        print(f"* **Actual Output:** {test_result.actual_output}")
        print(f"* **Expected Output:** {test_result.expected_output}")

        print("\n### 메트릭 결과 상세")
        # TestResult는 metrics_data 리스트를 가지고 있습니다.
        for metric in test_result.metrics_data:
            print(f"\n--- [ {metric.name} ] ---")
            print(f"* **메트릭 성공 여부:** {'성공' if metric.success else '실패'}")
            print(
                f"* **점수 (Score):** {metric.score:.2f} (임계값: {metric.threshold:.2f})"
            )
            print(f"* **평가 이유 (Reason):** {metric.reason}")
            # print(f"* **평가 모델:** {metric.evaluation_model}")
