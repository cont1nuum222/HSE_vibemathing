#!/usr/bin/env python3
"""Точные проверки общей формулы для d=2,3.

Запуск: python verify_sparre_andersen.py
Сторонние библиотеки не нужны (Python 3.10+).

Это воспроизводимый Python-перенос алгоритма, который в ходе исследования
исполнялся на JavaScript. Все определители, веса и счётчики целочисленные;
итоговые вероятности представлены объектами Fraction.

Проверяемая формула (для фиксированного набора приращений):

 K = 1_{rank(X)=d} * sum_pi (-1)^(d-r_pi) * w_pi * I_pi,
 w_pi = product_B (|B|-1)!, T_B = sum_{i in B} X_i,
 r_pi = rank(T_B), I_pi = 1_{0 in relint conv(T_B)}.

Здесь K — число подходящих перестановок *индексов*, а
q_{n,d} = 1/2 - E[K]/(2*n!).

Вторая, независимая проверка использует прямой перебор траекторий и
опорные гиперплоскости выпуклой оболочки, не используя формулу для K.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import factorial, prod
import sys


# Для удобства вычисления векторных произведений и рангов
# векторы из R^2 дополняются нулевой третьей координатой.
ZERO = (0, 0, 0)


def pad(x):
    return tuple(x) + (0,) * (3 - len(x))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def rank(vectors):
    """Точный ранг набора целочисленных векторов в R^2 или R^3."""
    a = next((v for v in vectors if v != ZERO), None)
    if a is None:
        return 0
    normal = next((cross(a, b) for b in vectors if cross(a, b) != ZERO), None)
    if normal is None:
        return 1
    return 3 if any(dot(normal, b) != 0 for b in vectors) else 2


def determinant(matrix):
    """Разложение по первой строке: размер матрицы не превышает 4."""
    n = len(matrix)
    if n == 0:
        return 1
    if n == 1:
        return matrix[0][0]
    return sum(
        (-1 if j % 2 else 1) * matrix[0][j]
        * determinant(tuple(row[:j] + row[j + 1:] for row in matrix[1:]))
        for j in range(n)
    )


# Метод 1: геометрический критерий для упорядоченной траектории.
def interior_of_trajectory(steps, d):
    """True, если 0 строго внутри conv(0, S_1, ..., S_n) в R^d."""
    s = ZERO
    partial_sums = []
    for x in steps:
        s = add(s, x)
        partial_sums.append(s)

    if rank(partial_sums) != d:
        return False

    # При полном ранге 0 на границе выпуклого многогранника тогда
    # и только тогда, когда найдётся опорная гиперплоскость через 0.
    # Достаточно проверить гиперплоскости, порождённые d-1 независимыми S_i.
    def supporting(normal):
        values = [dot(normal, s) for s in partial_sums]
        return min(values) >= 0 or max(values) <= 0

    if d == 2:
        for x, y, z in partial_sums:
            if (x != 0 or y != 0) and supporting((-y, x, 0)):
                return False
    elif d == 3:
        for a, b in combinations(partial_sums, 2):
            normal = cross(a, b)
            if normal != ZERO and supporting(normal):
                return False
    else:
        raise ValueError("Скрипт предназначен для d=2 или d=3")
    return True


# Метод 2: проверка относительной внутренности через положительные веса.
@lru_cache(maxsize=None)
def index_subsets(n, size):
    return tuple(combinations(range(n), size))


def positive_simplex(columns, indices, d):
    """Есть ли строго положительное решение на независимой опоре indices?

    Столбцы имеют вид (T_i, 1). Решаем A*lambda=(0,...,0,1)
    правилом Крамера, затем проверяем все строки исходной системы.
    """
    size = len(indices)
    matrix = tuple(tuple(columns[j][i] for j in indices) for i in range(d + 1))
    rhs = (0,) * d + (1,)

    for rows in index_subsets(d + 1, size):
        square = tuple(matrix[i] for i in rows)
        denominator = determinant(square)
        if denominator == 0:
            continue

        numerators = []
        for j in range(size):
            replaced = tuple(
                row[:j] + (rhs[rows[i]],) + row[j + 1:]
                for i, row in enumerate(square)
            )
            numerators.append(determinant(replaced))

        # lambda_j = numerator_j / denominator. Никаких float.
        if not all(num * denominator > 0 for num in numerators):
            return False
        return all(
            dot(row, numerators) == rhs[i] * denominator
            for i, row in enumerate(matrix)
        )

    # Ни один квадратный минор не дал независимых столбцов.
    return False


@lru_cache(maxsize=None)
def origin_in_relative_interior(points, d):
    """Проверяет 0 in relint conv(points), в том числе при пониженном ранге.

    0 лежит в relint тогда и только тогда, когда все точки имеют строго
    положительные коэффициенты в некотором выпуклом представлении 0.
    Множество неотрицательных представлений — компактный многогранник.
    Достаточно проверить его вершины: их опоры имеют независимые
    дополненные столбцы и размер не больше rank(points)+1. Если каждый
    индекс входит хотя бы в одну положительную опору, усреднение таких
    решений даёт представление со всеми строго положительными весами.

    points передаётся отсортированным кортежем для кеширования.
    """
    if not points:
        return False
    r = rank(points)
    k = len(points)
    columns = tuple(p[:d] + (1,) for p in points)
    covered = set()

    for size in range(1, min(k, r + 1) + 1):
        for indices in index_subsets(k, size):
            if all(j in covered for j in indices):
                continue
            if positive_simplex(columns, indices, d):
                covered.update(indices)
                if len(covered) == k:
                    return True
    return False


@lru_cache(maxsize=None)
def partitions(n):
    """Все разбиения {0,...,n-1} на непустые неупорядоченные блоки."""
    result = []

    def visit(i, blocks):
        if i == n:
            partition = tuple(tuple(b) for b in blocks)
            weight = prod(factorial(len(b) - 1) for b in partition)
            result.append((partition, weight))
            return
        # Добавляем i в один из уже существующих блоков либо создаём новый.
        for j in range(len(blocks)):
            blocks[j].append(i)
            visit(i + 1, blocks)
            blocks[j].pop()
        blocks.append([i])
        visit(i + 1, blocks)
        blocks.pop()

    visit(0, [])
    return tuple(result)


def formula_K(steps, d):
    """Знакопеременная сумма по разбиениям для фиксированного набора."""
    if rank(steps) != d:
        return 0
    answer = 0
    for partition, weight in partitions(len(steps)):
        block_sums = []
        for block in partition:
            total = ZERO
            for i in block:
                total = add(total, steps[i])
            block_sums.append(total)
        sums = tuple(sorted(block_sums))
        if origin_in_relative_interior(sums, d):
            sign = (-1) ** (d - rank(sums))
            answer += sign * weight
    return answer


@dataclass(frozen=True)
class Case:
    name: str
    d: int
    n: int
    support: tuple
    weights: tuple
    expected_q: Fraction


def cases():
    """Распределения и точные контрольные значения из статьи.

    Целочисленные веса означают P(X=support[i])=weights[i]/sum(weights).
    """
    a2 = ((1, 0), (-1, 1), (-1, -2))
    b2 = ((1, 0), (0, 1), (-1, -1))
    c2 = ((0, 0),) + a2
    d2 = ((-1, 0), (0, 0), (1, 0))
    a3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-4, -3, -2))
    b3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1))
    c3 = ((0, 0, 0),) + a3
    d3 = tuple(pad(x) for x in a2)
    f = Fraction
    return [
        Case("A2", 2, 3, a2, (1, 1, 1), f(13, 27)),
        Case("A2", 2, 4, a2, (1, 1, 1), f(77, 162)),
        Case("A2", 2, 5, a2, (1, 1, 1), f(25, 54)),
        Case("B2", 2, 3, b2, (1, 1, 1), f(1, 2)),
        Case("B2", 2, 5, b2, (1, 1, 1), f(79, 162)),
        Case("C2", 2, 5, c2, (2, 1, 1, 1), f(3027, 6250)),
        Case("D2", 2, 5, d2, (1, 1, 1), f(1, 2)),
        Case("A3", 3, 4, a3, (1, 1, 1, 1), f(255, 512)),
        Case("A3", 3, 5, a3, (1, 1, 1, 1), f(509, 1024)),
        Case("A3", 3, 6, a3, (1, 1, 1, 1), f(4057, 8192)),
        Case("B3", 3, 4, b3, (1, 1, 1, 1), f(1, 2)),
        Case("B3", 3, 7, b3, (1, 1, 1, 1), f(2045, 4096)),
        Case("C3", 3, 5, c3, (2, 1, 1, 1, 1), f(485, 972)),
        Case("C3", 3, 6, c3, (2, 1, 1, 1, 1), f(5165, 10368)),
        Case("D3", 3, 5, d3, (1, 1, 1), f(1, 2)),
    ]


def verify(case):
    """Сравниваем формулу с независимым перебором для каждого набора."""
    support = tuple(pad(x) for x in case.support)
    n, d = case.n, case.d
    m = len(support)
    denominator = sum(case.weights) ** n
    n_factorial = factorial(n)

    # Группируем упорядоченные слова по кратностям значений приращений.
    counts_of_words = defaultdict(int)
    counts_of_hits = defaultdict(int)
    rank_deficient_words = 0
    for word in product(range(m), repeat=n):
        key = tuple(word.count(j) for j in range(m))
        steps = tuple(support[j] for j in word)
        counts_of_words[key] += 1
        if rank(steps) != d:
            rank_deficient_words += 1
        if interior_of_trajectory(steps, d):
            counts_of_hits[key] += 1

    mass_direct = 0
    sum_K = 0
    success_words = 0
    for multiplicities, number_of_words in counts_of_words.items():
        steps = tuple(
            x for x, count in zip(support, multiplicities) for _ in range(count)
        )
        positive = counts_of_hits[multiplicities]
        weight = prod(w ** c for w, c in zip(case.weights, multiplicities))
        relabelings = prod(factorial(c) for c in multiplicities)

        assert number_of_words * relabelings == n_factorial
        K = formula_K(steps, d)

        # Условие сильнее совпадения итоговой вероятности: для каждого
        # отдельного неупорядоченного набора должны совпасть числа K.
        expected_K = positive * relabelings
        assert K == expected_K, (
            f"Ошибка: {case.name}, n={n}, кратности {multiplicities}; "
            f"формула K={K}, перебор K={expected_K}"
        )
        assert 0 <= K <= n_factorial
        success_words += positive
        mass_direct += positive * weight
        sum_K += K * number_of_words * weight

    p_direct = Fraction(mass_direct, denominator)
    p_formula = Fraction(sum_K, n_factorial * denominator)
    q_direct = (1 - p_direct) / 2
    q_formula = (1 - p_formula) / 2
    assert p_direct == p_formula
    assert q_direct == q_formula == case.expected_q
    assert sum(counts_of_words.values()) == m ** n
    return {
        "case": case.name, "d": d, "n": n,
        "words": m ** n, "groups": len(counts_of_words),
        "rank_deficient_words": rank_deficient_words,
        "success_words": success_words,
        "p_direct": p_direct, "p_formula": p_formula,
        "q_direct": q_direct, "q_formula": q_formula,
    }


def main():
    # В том числе при перенаправлении вывода в файл в Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    results = []
    print("Точные проверки общей формулы (перебор и разбиения)")
    print("Закон d n | слов   наборов | P(H) перебор  P(H) формула | q перебор  q формула", flush=True)
    for case in cases():
        result = verify(case)
        results.append(result)
        print(
            f"{result['case']:5} {result['d']} {result['n']} | "
            f"{result['words']:6} {result['groups']:8} | "
            f"{str(result['p_direct']):>12} {str(result['p_formula']):>13} | "
            f"{str(result['q_direct']):>10} {str(result['q_formula']):>10}",
            flush=True,
        )
    total_words = sum(row["words"] for row in results)
    total_groups = sum(row["groups"] for row in results)
    assert len(results) == 15
    assert total_words == 42897
    assert total_groups == 841
    print(f"\nПроверено {len(results)} комбинаций закона и n.")
    print(f"Всего упорядоченных слов: {total_words}")
    print(f"Всего неупорядоченных наборов: {total_groups}")
    print("Все формулы, контрольные значения и числа перестановок совпали.")


if __name__ == "__main__":
    main()
