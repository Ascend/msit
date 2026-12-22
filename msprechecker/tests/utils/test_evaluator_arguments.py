# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Mulan PSL v2.

from msprechecker.utils.evaluator import Evaluator


def test_function_with_two_arguments():
    assert Evaluator.evaluate("int('10', 2)") == 2


def test_single_argument_function_is_unchanged():
    assert Evaluator.evaluate("int('10')") == 10


def test_argument_count_resets_between_calls():
    assert Evaluator.evaluate("int('10', 2) == 2 and int('11', 2) == 3") is True


def test_nested_calls_keep_independent_argument_counts():
    assert Evaluator.evaluate("int('10', int('11', 2))") == 3
