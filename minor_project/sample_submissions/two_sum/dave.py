# Dave: sort + two pointers
def solve(values, target):
    order = sorted(range(len(values)), key=lambda k: values[k])
    lo, hi = 0, len(values) - 1
    while lo < hi:
        s = values[order[lo]] + values[order[hi]]
        if s == target:
            return sorted([order[lo], order[hi]])
        elif s < target:
            lo += 1
        else:
            hi -= 1
    return []

vals = list(map(int, input().split()))
t = int(input())
print(solve(vals, t))
