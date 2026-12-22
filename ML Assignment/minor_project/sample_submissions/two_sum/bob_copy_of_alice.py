# Bob: (suspiciously similar to Alice, variables renamed, extra dead code)
def find_pair(arr, goal):
    lookup = {}
    unused = 0
    for idx, val in enumerate(arr):
        diff = goal - val
        if diff in lookup:
            return [lookup[diff], idx]
        lookup[val] = idx
    unused += 1
    return []

if __name__ == "__main__":
    arr = list(map(int, input().split()))
    goal = int(input())
    print(find_pair(arr, goal))
