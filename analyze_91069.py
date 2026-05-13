"""
快速分析91069的因数分解
"""
n = 91069

print(f"数据点数: {n}")
print(f"\n可能的因数分解:")

# 找出所有因数对
factors = []
for i in range(1, int(n**0.5) + 1):
    if n % i == 0:
        factors.append((i, n // i))

for f1, f2 in factors:
    print(f"  {f1} × {f2} = {f1 * f2}")

# 检查常见的GPR道数
print(f"\n常见GPR道数的整除情况:")
for traces in [64, 128, 256, 512, 1024]:
    quotient = n / traces
    remainder = n % traces
    print(f"  {traces} traces: {n}/{traces} = {quotient:.2f} (余{remainder})")

# 最接近的方形
side = int(n**0.5)
print(f"\n最接近的方形: {side} × {side} = {side*side} (差{n - side*side}个点)")
print(f"或: {side} × {side+1} = {side*(side+1)} (差{n - side*(side+1)}个点)")
print(f"或: {side+1} × {side+1} = {(side+1)*(side+1)} (差{(side+1)*(side+1) - n}个点)")
