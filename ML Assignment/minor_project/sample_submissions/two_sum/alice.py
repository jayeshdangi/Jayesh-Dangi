# Alice: hash map approach
def two_sum(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        need = target - n
        if need in seen:
            return [seen[need], i]
        seen[n] = i
    return []

if __name__ == "__main__":
    nums = list(map(int, input().split()))
    target = int(input())
    print(two_sum(nums, target))
