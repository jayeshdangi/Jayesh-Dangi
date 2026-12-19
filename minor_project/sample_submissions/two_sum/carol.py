# Carol: brute force, her own work
def two_sum(nums, target):
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                return [i, j]
    return []

nums = [int(x) for x in input().split()]
target = int(input())
print(two_sum(nums, target))
