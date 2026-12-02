from fractions import Fraction
a = Fraction(6, 8)  # 自动约分为 3/4
b = Fraction("0.1")
print(a + b, a - b, a * b, a / b)
print(a.numerator, a.denominator)  # 分子与分母


from decimal import Decimal, getcontext
getcontext().prec = 50  # 运算的有效数字位数
a, b = Decimal("0.1"), Decimal("0.2")
print(a + b, a * b)
print(Decimal("2").sqrt())


from math import isqrt
r = isqrt(10 ** 100 + 123)  # 平方根向下取整


import sys
sys.set_int_max_str_digits(0)  # Python 3.11+，关闭整数十进制转换的位数限制


# 先粘贴前文 bootstrap；此版用 yield 交回结果，不能用 return ans
@bootstrap
def fac(n):
    if n == 0:
        yield 1
    else:
        x = yield fac(n - 1)  # 接收子调用的结果
        yield n * x
print(fac(5))  # 120


x = 1
def outer():
    y = 2  # 局部变量
    def inner():
        global x
        nonlocal y
        x, y = x + 1, y + 1
    inner()
    return y
print(outer(), x)  # 3 2


from itertools import product, combinations

print(list(product("ab", repeat=2)))
# [('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')]
print(list(combinations("abc", 2)))
# [('a', 'b'), ('a', 'c'), ('b', 'c')]
